#!/usr/bin/env python3
"""Exposure audit: scan everything the agent could see, with no model.

For every case, build the exposure (physician system prompt, task and tool
definitions, the result of every tool without arguments, and the patient's
system prompt; see adni_agent/exposure.py), then count:

1. gold field names, and the values of gold date fields;
2. diagnosis vocabulary (a relative's dementia in family history apart);
3. time: dates after the index date, negative day or month offsets, and
   index-view rows dated after the index that are shown as the index visit;
   and every absolute date or calendar year the agent can see (YYYY-MM-DD,
   MM/DD/YYYY, YYYY-MM, MM/YYYY, MM-YYYY, and a year alone in a date or
   year field), whatever its value, per tool and field;
4. identifiers: the case's RID, PTIDs, image IDs, visit codes, ADNI phases;
5. values of hidden case fields (demographics, genetics, provenance and other
   trace-only fields, prior-visit codes) appearing in the exposure;
6. cognitive drugs in the medication list, per gold group (a shortcut, not
   leakage);
7. data availability per gold group.

Outputs in --out-dir, named after the mask (<mask> is mask_none or
mask_no_criteria):
  leakage_audit_<mask>.json, .md              counts only, shareable
  leakage_snippets_<mask>_DO_NOT_SHARE.md     each hit in context, local only

With --check-gold-independence the script instead builds every exposure
twice, once from the cases as they are (gold folder in place) and once from
copies next to an empty gold folder, and writes gold_independence_<mask>.json/.md:
how many cases hash identically, and how many gold files were opened.

Example:
    python -m scripts.leakage_audit --cases-dir <out>/adni_cases \\
        --gold-dir <out>/adni_gold --out-dir <audit folder>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adni_agent.agents.patient import DEFAULT_PATIENT_PROMPT_VERSION, PATIENT_ECOG
from adni_agent.agents.physician import DEFAULT_PHYSICIAN_PROMPT_VERSION
from adni_agent.run_metadata import inside_repository
from adni_agent.session import load_case, load_gold
from adni_agent.exposure import STATIC_SOURCES, build_exposure, exposure_hash, exposure_texts
from adni_agent.mri_model import (
    DEFAULT_MRI_MODEL,
    MRI_LABELS,
    TOOL_NAME as MRI_TOOL_NAME,
)
from adni_agent.progression_model import (
    CURRENT_ONLY,
    DEFAULT_PROGRESSION_MODEL,
    TOOL_NAME as PROGRESSION_TOOL_NAME,
)
from adni_agent.leakage_checks import (
    COGNITIVE_DRUG_PATTERNS,
    DIAGNOSIS_PATTERNS,
    FAMILY_HISTORY_MARKER,
    GOLD_DATE_FIELDS,
    GOLD_NAME_PATTERNS,
    IDENTIFIER_PATTERNS,
    case_rid,
    cognitive_drugs_in,
    date_spellings,
    CALENDAR_YEAR_LABEL,
    DATE_FORMAT_LABELS,
    calendar_year,
    find_dates,
    find_dates_by_format,
    find_matches,
    general_path,
    iter_leaves,
    parse_iso_date,
    rid_pattern,
    snippet,
)
from adni_agent.masking import (
    DEFAULT_MASK,
    MASK_PRESETS,
    MaskSettings,
    mask_settings,
)
from adni_agent.schemas import AgentCase, GoldEvaluationData
from adni_agent.free_text import FREE_YEAR
from adni_agent.tools.extraction import TRACE_ONLY_FIELDS


NO_GOLD_FILE = "no_gold_file"
NO_GOLD_DIAGNOSIS = "no_gold_diagnosis"

# Exposure sources of diagnose_from_mri; their diagnosis vocabulary is expected.
MRI_MODEL_SOURCES = frozenset(
    {f"tool:{MRI_TOOL_NAME}", f"tool_definition:{MRI_TOOL_NAME}"}
)

# Exposure sources of predict_progression (called once per state, as
# "tool:predict_progression:<state>"), and the availability line that names
# it; their diagnosis vocabulary is expected too.
PROGRESSION_MODEL_DEFINITION = f"tool_definition:{PROGRESSION_TOOL_NAME}"
PROGRESSION_MODEL_RESULT_PREFIX = f"tool:{PROGRESSION_TOOL_NAME}:"
PROGRESSION_AVAILABILITY_PATH = "data.progression_model"


def is_progression_model_source(source: str, path: str) -> bool:
    return (
        source == PROGRESSION_MODEL_DEFINITION
        or source.startswith(PROGRESSION_MODEL_RESULT_PREFIX)
        or (source == "tool:check_data_availability" and path.startswith(PROGRESSION_AVAILABILITY_PATH))
    )


# Days after the index at which a row may still count as the index visit.
INDEX_VISIT_WINDOW_DAYS = 30

# Offsets shown in place of absolute dates (adni_agent/relative_dates.py); a
# negative one means a date after the index.
RELATIVE_DATE_FIELDS = frozenset(
    {
        "acquisition_days_before_index",
        "started_months_before_index",
        "ended_months_before_index",
        "started_years_before_index",
        "ended_years_before_index",
        "onset_years_before_index",
    }
)

# Agent-visible free text, written by people: it can hold years ("hip
# replacement 2009"). Counted here (free_text_years). Health-problem text is
# rewritten for the agent (adni_agent/free_text.py), so its count should be 0;
# medication names are shown as written.
FREE_TEXT_PATHS = frozenset(
    {
        ("tool:get_clinical_history", "data.health_problems[].description"),
        ("tool:get_clinical_history", "data.medication_records[].name"),
    }
)
FREE_TEXT_YEAR = FREE_YEAR
FREE_TEXT_YEAR_TERM = "4-digit year 1900-2039"

CHECKS = (
    "gold_field_names",
    "gold_date_values",
    "diagnosis_vocabulary",
    "diagnosis_vocabulary_family_history",
    "diagnosis_vocabulary_mri_model",
    "diagnosis_vocabulary_progression_model",
    "time",
    "absolute_dates",
    "free_text_years",
    "identifiers",
    "hidden_field_values",
    "hidden_field_copies",
)

# Hidden sections of tool_data: stored, but no tool returns them.
HIDDEN_SECTIONS = ("demographics", "genetics")

# Hidden fields that only hold copies or descriptions of what a tool shows
# anyway (raw source values, units, provenance) and prior-visit labels. A
# value held only by these is counted as hidden_field_copies (expected);
# any other hidden value (demographics, genetics, the index date, image IDs,
# batches, withheld measurements) stays in hidden_field_values.
COPY_FIELDS = frozenset(
    {"source_values", "measurement_metadata", "provenance", "description_dictionary_metadata",
     "assay_provenance",
     # A medication's stored status, which the tool shows in plain words.
     "status_at_index", "status_summary", "status_basis"}
)
LONGITUDINAL_VISIT = re.compile(r"^tool_data\.longitudinal_data\.[^.]+\[\]\.visit$")


def is_copy_path(path: str) -> bool:
    """Whether a hidden field only copies or describes shown data."""

    if LONGITUDINAL_VISIT.match(path):
        return True

    parts = [part.replace("[]", "") for part in path.split(".")]

    if len(parts) > 1 and parts[1] in HIDDEN_SECTIONS:
        return False

    trace_only = [part for part in parts if part in TRACE_ONLY_FIELDS]
    return bool(trace_only) and all(part in COPY_FIELDS for part in trace_only)
TRIVIAL_VALUES = frozenset(
    {"yes", "no", "unknown", "none", "null", "true", "false", "not_applicable"}
)


# Hidden values


def hidden_values(case: AgentCase) -> list[tuple[str, str]]:
    """(field path, value as text) for hidden case fields worth searching.

    Strings of three or more characters (other than yes/no/unknown-style
    words) and numbers of four or more digits; shorter values match too much
    unrelated text to mean anything.
    """

    tool_data = case.tool_data.model_dump(mode="json")
    found: set[tuple[str, str]] = set()

    def keep(path: str, value: Any) -> None:
        if isinstance(value, bool):
            return

        if isinstance(value, (int, float)):
            text = str(value)

            if len(str(abs(int(value)))) >= 4:
                found.add((general_path(path), text))

            return

        text = str(value).strip()

        if len(text) >= 3 and text.casefold() not in TRIVIAL_VALUES:
            found.add((general_path(path), text))

    for section in HIDDEN_SECTIONS:
        for path, kind, value in iter_leaves(tool_data.get(section) or {}, f"tool_data.{section}"):
            if kind == "value":
                keep(path, value)

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{path}.{key}"

                if key in TRACE_ONLY_FIELDS:
                    for leaf_path, kind, leaf in iter_leaves(item, child):
                        if kind == "value":
                            keep(leaf_path, leaf)
                else:
                    walk(item, child)
        elif isinstance(value, list):
            for position, item in enumerate(value):
                walk(item, f"{path}[{position}]")

    for section, block in tool_data.items():
        if section not in HIDDEN_SECTIONS:
            walk(block, f"tool_data.{section}")

    # Prior-visit records keep their visit code, but the series do not show it.
    for group, records in (tool_data.get("longitudinal_data") or {}).items():
        for position, record in enumerate(records or []):
            if isinstance(record, dict) and record.get("visit") is not None:
                keep(f"tool_data.longitudinal_data.{group}[{position}].visit", record["visit"])

    return sorted(found)


def value_pattern(value: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])")


INDEX_DATE_TERM = "index date (held by hidden fields, including index_date)"


def hidden_terms(
    values: list[tuple[str, str]],
    index: date | None,
) -> list[tuple[str, str, re.Pattern[str], str]]:
    """One (term, value, pattern, check) per distinct hidden value.

    Many provenance fields hold the same date, so each value is searched once
    and named by its first field and how many others hold it. The index
    date is named as such: no tool may show it. The check is
    hidden_field_copies when every field holding the value is a copy field
    (is_copy_path), otherwise hidden_field_values.
    """

    by_value: dict[str, list[str]] = defaultdict(list)

    for path, value in values:
        by_value[value].append(path)

    terms = []

    for value, paths in sorted(by_value.items()):
        paths = sorted(set(paths))

        is_index_date = index is not None and value == index.isoformat()

        if is_index_date:
            term = INDEX_DATE_TERM
        elif len(paths) == 1:
            term = paths[0]
        else:
            term = f"{paths[0]} (+{len(paths) - 1} more fields)"

        copies = not is_index_date and all(is_copy_path(path) for path in paths)
        terms.append((term, value, value_pattern(value),
                      "hidden_field_copies" if copies else "hidden_field_values"))

    return terms


# Case facts


def case_index_date(case: AgentCase, gold: GoldEvaluationData | None) -> date | None:
    """The index date as the case stores it, else as gold has it."""

    tool_data = case.tool_data
    candidates = [
        tool_data.demographics.get("index_visit_date"),
        *(
            block.get("index_date")
            for block in (
                tool_data.cognitive_assessments,
                tool_data.clinical_history,
                tool_data.mri_features,
            )
            if isinstance(block, dict)
        ),
        gold.index_date if gold is not None else None,
    ]

    for candidate in candidates:
        parsed = parse_iso_date(candidate) if candidate else None

        if parsed is not None:
            return parsed

    return None


def diagnosis_group(gold: GoldEvaluationData | None) -> str:
    if gold is None:
        return NO_GOLD_FILE

    return gold.gold_cognitive_state or NO_GOLD_DIAGNOSIS


# Collecting hits


@dataclass
class Tally:
    """Counts by (check, term, source, path), and cases per check and group."""

    hits: Counter = field(default_factory=Counter)
    cases: dict = field(default_factory=lambda: defaultdict(set))
    group_cases: dict = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(set))
    )
    snippets: list = field(default_factory=list)

    def add(
        self,
        case_id: str | None,
        group: str | None,
        check: str,
        term: str,
        source: str,
        path: str,
        context: str,
    ) -> None:
        key = (check, term, source, general_path(path))
        self.hits[key] += 1

        if case_id is not None:
            self.cases[key].add(case_id)
            self.group_cases[check][group].add(case_id)

        self.snippets.append((case_id or "(same for every case)", check, term, source, path, context))

    def rows(self, checks: Iterable[str] | None = None) -> list[dict[str, Any]]:
        wanted = set(checks) if checks is not None else None
        return [
            {
                "check": check,
                "term": term,
                "source": source,
                "path": path,
                "hits": count,
                "cases": len(self.cases.get((check, term, source, path), ())),
            }
            for (check, term, source, path), count in sorted(self.hits.items())
            if wanted is None or check in wanted
        ]


def scan_text_patterns(
    tally: Tally,
    case_id: str | None,
    group: str | None,
    source: str,
    path: str,
    text: str,
    extra_identifiers: dict[str, re.Pattern[str]] | None = None,
) -> None:
    """Checks 1, 2 and 4 on one piece of text."""

    for match in find_matches(text, GOLD_NAME_PATTERNS):
        tally.add(case_id, group, "gold_field_names", match.label, source, path,
                  snippet(text, match.start, match.end))

    if source in MRI_MODEL_SOURCES:
        # The tool's name, description and result are about cognitive
        # state by design.
        check = "diagnosis_vocabulary_mri_model"
    elif is_progression_model_source(source, path):
        # The tool's name, enum and result name cognitive states by design.
        check = "diagnosis_vocabulary_progression_model"
    elif FAMILY_HISTORY_MARKER in path:
        check = "diagnosis_vocabulary_family_history"
    else:
        check = "diagnosis_vocabulary"

    for match in find_matches(text, DIAGNOSIS_PATTERNS):
        tally.add(case_id, group, check, match.label, source, path,
                  snippet(text, match.start, match.end))

    patterns = {**IDENTIFIER_PATTERNS, **(extra_identifiers or {})}

    for match in find_matches(text, patterns):
        tally.add(case_id, group, "identifiers", match.label, source, path,
                  snippet(text, match.start, match.end))


def scan_static(tally: Tally, exposure: dict[str, Any]) -> None:
    """Scan the text that is the same for every case, once."""

    for source, path, item in exposure_texts(exposure):
        if source in STATIC_SOURCES or source.startswith("tool_definition:"):
            scan_text_patterns(tally, None, None, source, path, str(item))
            scan_absolute_dates(tally, None, None, source, path, item)


def scan_absolute_dates(
    tally: Tally,
    case_id: str | None,
    group: str | None,
    source: str,
    path: str,
    item: Any,
) -> None:
    """Every absolute date or calendar year in one leaf, by format.

    Unlike check 3's date_after_index, this counts dates whatever their
    value: the agent should see offsets from the index, not calendar dates.
    """

    year = calendar_year(path, item)

    if year is not None:
        tally.add(case_id, group, "absolute_dates", CALENDAR_YEAR_LABEL, source, path,
                  f"{path} = {item}")
        return

    if not isinstance(item, str):
        return

    for kind, _, start, end in find_dates_by_format(item):
        tally.add(case_id, group, "absolute_dates", DATE_FORMAT_LABELS[kind], source, path,
                  snippet(item, start, end))


def scan_free_text_years(
    tally: Tally,
    case_id: str | None,
    group: str | None,
    source: str,
    path: str,
    item: Any,
) -> int:
    """Count the four-digit years (1900-2039, doses excluded) in one free-text leaf."""

    if not isinstance(item, str) or (source, general_path(path)) not in FREE_TEXT_PATHS:
        return 0

    found = 0

    # A year as adni_agent/free_text.py counts one: doses ("2000 mg") are not years.
    for match in FREE_TEXT_YEAR.finditer(item):
        tally.add(case_id, group, "free_text_years", FREE_TEXT_YEAR_TERM, source, path,
                  snippet(item, match.start(), match.end()))
        found += 1

    return found


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    return float(value)


def scan_time_fields(
    tally: Tally,
    case_id: str,
    group: str,
    source: str,
    path: str,
    item: Any,
    index: date | None,
) -> None:
    """Check 3 on one leaf: offsets, years and written dates."""

    value = number(item)
    leaf = path.rsplit(".", 1)[-1]
    label = f"{path} = {item}"

    if value is not None:
        in_days = ".days_before_index" in path and not path.endswith("#key")

        if in_days and value < 0:
            allowed = (
                source == "tool:get_cognitive_assessments"
                and value >= -INDEX_VISIT_WINDOW_DAYS
            )
            term = (
                "days_before_index_negative_within_index_window"
                if allowed
                else "days_before_index_negative"
            )
            tally.add(case_id, group, "time", term, source, path, label)

        if leaf == "recorded_months_before_index" and value < 0:
            tally.add(case_id, group, "time", "recorded_months_before_index_negative",
                      source, path, label)

        if re.search(r"\.months_before_index(\[\d+\])?$", path) and value < 0:
            tally.add(case_id, group, "time", "months_before_index_negative",
                      source, path, label)

        # The offsets adni_agent/relative_dates.py shows in place of absolute dates.
        if leaf in RELATIVE_DATE_FIELDS and value < 0:
            tally.add(case_id, group, "time", f"{leaf}_negative", source, path, label)

        if index is not None and leaf.endswith("_year") and value > index.year:
            tally.add(case_id, group, "time", "year_after_index", source, path, label)

        return

    if index is None or not isinstance(item, str):
        return

    for parsed, start, end in find_dates(item):
        if parsed > index:
            tally.add(case_id, group, "time", "date_after_index", source, path,
                      snippet(item, start, end))


def scan_index_row_offsets(
    tally: Tally,
    case: AgentCase,
    group: str,
) -> None:
    """Index-view rows dated after the index, from the hidden offsets.

    The tools show such a row at days_before_index 0 when it counts as the
    index visit, so the exposure alone cannot reveal it.
    """

    tool_data = case.tool_data.model_dump(mode="json")

    for path, kind, value in iter_leaves(tool_data, "tool_data"):
        if kind != "value" or ".index_row_offsets." not in path:
            continue

        offset = number(value)

        if offset is None or offset >= 0:
            continue

        term = (
            "index_row_dated_after_index_within_30_days"
            if offset >= -INDEX_VISIT_WINDOW_DAYS
            else "index_row_dated_more_than_30_days_after_index"
        )
        tally.add(case.case_id, group, "time", term, "case_file_hidden", path,
                  f"{path} = {value}")


@dataclass
class AuditSettings:
    mask: MaskSettings = DEFAULT_MASK

    def as_record(self) -> dict[str, str]:
        # The fixed settings are recorded as the runs record them.
        return {
            "physician_prompt": DEFAULT_PHYSICIAN_PROMPT_VERSION,
            "patient_prompt": DEFAULT_PATIENT_PROMPT_VERSION,
            "patient_ecog": PATIENT_ECOG,
            **self.mask.as_record(),
            "mri_model": DEFAULT_MRI_MODEL,
            "mri_labels": MRI_LABELS,
            "progression_model": DEFAULT_PROGRESSION_MODEL,
            "progression_dx_history": CURRENT_ONLY,
        }

    @property
    def file_label(self) -> str:
        """The mask label: mask_none or mask_no_criteria."""

        return self.mask.file_label

    def exposure(self, case: AgentCase) -> dict[str, Any]:
        return build_exposure(case, mask=self.mask)


def audit_cases(
    cases: list[AgentCase],
    golds: dict[str, GoldEvaluationData],
    settings: AuditSettings | None = None,
) -> tuple[dict[str, Any], list[tuple]]:
    """Run every check. Returns (counts-only report, snippets for review)."""

    settings = settings or AuditSettings()
    tally = Tally()
    group_sizes: Counter = Counter()
    drug_cases: dict = defaultdict(lambda: defaultdict(set))
    drug_anywhere: dict = defaultdict(lambda: defaultdict(set))
    availability: dict = defaultdict(Counter)
    cases_without_index_date = 0
    free_text_year_hits: Counter = Counter()
    static_done = False

    for case in cases:
        gold = golds.get(case.case_id)
        group = diagnosis_group(gold)
        group_sizes[group] += 1
        exposure = settings.exposure(case)

        if not static_done:
            scan_static(tally, exposure)
            static_done = True

        index = case_index_date(case, gold)
        cases_without_index_date += index is None
        rid = case_rid(case.case_id)
        extra_identifiers = {
            "case_id": re.compile(re.escape(case.case_id), re.IGNORECASE)
        }

        if rid is not None:
            extra_identifiers["rid_labelled"] = re.compile(
                rf"\bRID\W{{0,3}}{re.escape(rid)}(?!\d)", re.IGNORECASE
            )
            extra_identifiers["rid_bare_number"] = rid_pattern(rid)

        gold_dates = {}

        if gold is not None:
            for name in GOLD_DATE_FIELDS:
                parsed = parse_iso_date(getattr(gold, name, None) or "")

                if parsed is not None:
                    gold_dates[name] = date_spellings(parsed)

        hidden = hidden_terms(hidden_values(case), index)

        for source, path, item in exposure_texts(exposure):
            if source in STATIC_SOURCES or source.startswith("tool_definition:"):
                continue

            text = str(item)
            # The bare RID is searched only in text, not in field names: a
            # number or a fixed key (abeta42) that happens to hold its digits
            # says nothing.
            is_text = isinstance(item, str) and not path.endswith("#key")
            identifiers = (
                extra_identifiers
                if is_text
                else {k: v for k, v in extra_identifiers.items() if k != "rid_bare_number"}
            )
            scan_text_patterns(tally, case.case_id, group, source, path, text, identifiers)

            for name, spellings in gold_dates.items():
                for spelling in spellings:
                    position = text.find(spelling)

                    if position >= 0:
                        tally.add(case.case_id, group, "gold_date_values", name, source, path,
                                  snippet(text, position, position + len(spelling)))
                        break

            scan_time_fields(tally, case.case_id, group, source, path, item, index)
            scan_absolute_dates(tally, case.case_id, group, source, path, item)
            free_text_year_hits[group] += scan_free_text_years(
                tally, case.case_id, group, source, path, item
            )

            for hidden_path, value, pattern, check in hidden:
                if value not in text:
                    continue

                found = pattern.search(text)

                if found:
                    tally.add(case.case_id, group, check, hidden_path,
                              source, path, snippet(text, found.start(), found.end()))

            for drug in cognitive_drugs_in(text):
                drug_anywhere[drug][group].add(case.case_id)

        scan_index_row_offsets(tally, case, group)

        clinical = exposure["case"]["tools"].get("get_clinical_history", {}).get("data") or {}

        for record in clinical.get("medication_records") or []:
            if isinstance(record, dict):
                for drug in cognitive_drugs_in(record.get("name")):
                    drug_cases[drug][group].add(case.case_id)

        available = exposure["case"]["tools"].get("check_data_availability", {}).get("data") or {}

        for data_type, answer in available.items():
            availability[group][data_type] += answer == "yes"

    groups = sorted(group_sizes)
    any_drug = {
        group: len(set().union(*(drug_cases[drug][group] for drug in drug_cases)) if drug_cases else set())
        for group in groups
    }
    report = {
        "settings": settings.as_record(),
        "cases": len(cases),
        "cases_by_group": dict(sorted(group_sizes.items())),
        "cases_without_index_date": cases_without_index_date,
        "checks": {},
        "cases_with_hit_by_group": {
            check: {
                group: len(tally.group_cases[check].get(group, ()))
                for group in groups
            }
            for check in CHECKS
        },
        "cognitive_drugs": {
            "medication_list": {
                drug: {group: len(drug_cases[drug].get(group, ())) for group in groups}
                for drug in sorted(COGNITIVE_DRUG_PATTERNS)
            },
            "medication_list_any_drug": any_drug,
            "anywhere_in_exposure": {
                drug: {group: len(drug_anywhere[drug].get(group, ())) for group in groups}
                for drug in sorted(COGNITIVE_DRUG_PATTERNS)
            },
        },
        "availability_by_group": {
            group: dict(sorted(availability[group].items())) for group in groups
        },
        # Years in health-problem descriptions and medication names, counted
        # only: the audit changes no text.
        "free_text_years_by_group": {
            group: {
                "cases": len(tally.group_cases["free_text_years"].get(group, ())),
                "hits": free_text_year_hits[group],
            }
            for group in groups
        },
    }
    rows = tally.rows()
    report["static_text"] = [
        {key: row[key] for key in ("check", "term", "source", "path", "hits")}
        for row in rows
        if row["source"] in STATIC_SOURCES or row["source"].startswith("tool_definition:")
    ]

    for check in CHECKS:
        report["checks"][check] = [
            row
            for row in rows
            if row["check"] == check
            and not (row["source"] in STATIC_SOURCES or row["source"].startswith("tool_definition:"))
        ]

    return report, tally.snippets


# Gold-folder independence

_watch: dict[str, Any] = {"root": None, "opens": 0}
_hook_installed = False


def _audit_hook(event: str, arguments: tuple) -> None:
    root = _watch["root"]

    if root is None or event != "open" or not arguments:
        return

    target = arguments[0]

    if isinstance(target, int):
        return

    try:
        resolved = os.path.realpath(os.fsdecode(target))
    except (TypeError, ValueError):
        return

    if resolved == root or resolved.startswith(root + os.sep):
        _watch["opens"] += 1


def _watch_folder(folder: Path | None) -> None:
    global _hook_installed

    if not _hook_installed:
        sys.addaudithook(_audit_hook)
        _hook_installed = True

    _watch["root"] = os.path.realpath(folder) if folder is not None else None
    _watch["opens"] = 0


def check_gold_independence(
    cases_dir: Path,
    gold_dir: Path | None,
    settings: AuditSettings | None = None,
) -> dict[str, Any]:
    """Build every exposure with and without gold beside it; compare hashes.

    Pass A reads the cases where they are, with the gold folder in place.
    Pass B copies them next to an empty gold folder. Every file opened inside
    the real gold folder during either pass is counted.
    """

    settings = settings or AuditSettings()
    case_paths = sorted(cases_dir.glob("*.json"))
    hashes_a: dict[str, str] = {}
    hashes_b: dict[str, str] = {}
    opens = 0

    try:
        _watch_folder(gold_dir)

        for path in case_paths:
            hashes_a[path.name] = exposure_hash(settings.exposure(load_case(path)))

        opens += _watch["opens"]

        with tempfile.TemporaryDirectory() as temporary:
            copies = Path(temporary) / "adni_cases"
            copies.mkdir()
            (Path(temporary) / "adni_gold").mkdir()

            for path in case_paths:
                shutil.copyfile(path, copies / path.name)

            _watch_folder(gold_dir)

            for path in sorted(copies.glob("*.json")):
                hashes_b[path.name] = exposure_hash(settings.exposure(load_case(path)))

            opens += _watch["opens"]
    finally:
        _watch_folder(None)

    identical = sum(hashes_a[name] == hashes_b.get(name) for name in hashes_a)
    return {
        "settings": settings.as_record(),
        "cases": len(case_paths),
        "identical": identical,
        "different": len(case_paths) - identical,
        "gold_files_opened_while_building": opens,
        "gold_dir_given": gold_dir is not None,
    }


# Output


def markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    if not rows:
        return ["(none)", ""]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines += ["| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |" for row in rows]
    return lines + [""]


CHECK_TITLES = {
    "gold_field_names": "1. Gold field names",
    "gold_date_values": "1. Gold date values",
    "diagnosis_vocabulary": "2. Diagnosis vocabulary",
    "diagnosis_vocabulary_family_history": "2. Diagnosis vocabulary in family history (expected)",
    "diagnosis_vocabulary_mri_model": "2. Diagnosis vocabulary in diagnose_from_mri (expected)",
    "diagnosis_vocabulary_progression_model": "2. Diagnosis vocabulary in predict_progression (expected)",
    "time": "3. Time",
    "absolute_dates": "3. Absolute dates and calendar years visible to the agent",
    "free_text_years": "3. Four-digit years (1900-2039) in agent-visible free text (health problems rewritten; medication names as written)",
    "identifiers": "4. Identifiers",
    "hidden_field_values": "5. Hidden field values in the exposure",
    "hidden_field_copies": "5. Hidden copies of shown values: raw values, units, provenance, visit labels (expected)",
}


def report_markdown(report: dict[str, Any]) -> str:
    groups = list(report["cases_by_group"])
    lines = ["# Leakage audit (counts only)", ""]
    lines += [f"- {key}: `{value}`" for key, value in report["settings"].items()]
    lines += [
        f"- cases: {report['cases']} ({', '.join(f'{g}: {n}' for g, n in report['cases_by_group'].items())})",
        f"- cases without an index date: {report['cases_without_index_date']}",
        "",
        "Counts are hits and cases with at least one hit. Paths drop list "
        "positions; `#key` means the match is in a field name.",
        "",
        "## Cases with a hit, by gold group",
        "",
    ]
    lines += markdown_table(
        ["Check", *groups],
        [
            [CHECK_TITLES[check], *(report["cases_with_hit_by_group"][check].get(g, 0) for g in groups)]
            for check in CHECKS
        ],
    )

    for check in CHECKS:
        lines += [f"## {CHECK_TITLES[check]}", ""]
        lines += markdown_table(
            ["Term", "Source", "Path", "Hits", "Cases"],
            [[r["term"], r["source"], f"`{r['path']}`", r["hits"], r["cases"]] for r in report["checks"][check]],
        )

    lines += [
        "## Text that is the same for every case",
        "",
        "Physician prompt, task and tool definitions, scanned once.",
        "",
    ]
    lines += markdown_table(
        ["Check", "Term", "Source", "Path", "Hits"],
        [[r["check"], r["term"], r["source"], f"`{r['path']}`", r["hits"]] for r in report["static_text"]],
    )

    drugs = report["cognitive_drugs"]
    lines += ["## 6. Cognitive drugs (cases, by gold group)", "", "In the medication list:", ""]
    lines += markdown_table(
        ["Drug", *groups],
        [[drug, *(counts.get(g, 0) for g in groups)] for drug, counts in drugs["medication_list"].items()]
        + [["any of them", *(drugs["medication_list_any_drug"].get(g, 0) for g in groups)]],
    )
    lines += ["Named anywhere in the exposure:", ""]
    lines += markdown_table(
        ["Drug", *groups],
        [[drug, *(counts.get(g, 0) for g in groups)] for drug, counts in drugs["anywhere_in_exposure"].items()],
    )

    lines += ["## Four-digit years in free text, by gold group", "",
              "Health-problem descriptions and medication names; the text is shown unchanged.", ""]
    lines += markdown_table(
        ["", *groups],
        [[key, *(report["free_text_years_by_group"][g][key] for g in groups)] for key in ("cases", "hits")],
    )

    data_types = sorted({t for counts in report["availability_by_group"].values() for t in counts})
    lines += ["## 7. Data available (cases answering yes), by gold group", ""]
    lines += markdown_table(
        ["Data type", *groups],
        [[t, *(report["availability_by_group"][g].get(t, 0) for g in groups)] for t in data_types]
        + [["cases in group", *(report["cases_by_group"][g] for g in groups)]],
    )
    return "\n".join(lines)


def snippets_markdown(snippets: list[tuple]) -> str:
    lines = [
        "# DO NOT SHARE: leakage audit hits in context",
        "",
        "Contains participant data (case IDs, values, text). Keep this file local.",
        "",
    ]

    for case_id, check, term, source, path, context in snippets:
        lines.append(f"- `{case_id}` | {check} | {term} | {source} | `{path}`: {context}")

    return "\n".join(lines) + "\n"


def independence_markdown(result: dict[str, Any]) -> str:
    lines = ["# Gold-folder independence (counts only)", ""]
    lines += [f"- {key}: `{value}`" for key, value in result["settings"].items()]
    lines += [
        f"- cases: {result['cases']}",
        f"- identical exposure hashes: {result['identical']}",
        f"- different: {result['different']}",
        f"- gold files opened while building: {result['gold_files_opened_while_building']}",
        "",
        "Expected: every hash identical and no gold file opened.",
    ]
    return "\n".join(lines) + "\n"


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--gold-dir", type=Path, default=None,
                        help="Gold JSON folder, for diagnosis groups and gold values.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mask", choices=MASK_PRESETS, default="none")
    parser.add_argument("--check-gold-independence", action="store_true",
                        help="Only compare exposures built with and without gold beside the cases.")
    return parser


def main(arguments: list[str] | None = None) -> int:
    parser = build_argument_parser()
    parsed = parser.parse_args(arguments)

    if inside_repository(parsed.out_dir):
        parser.error("--out-dir must be outside the repository: the snippets file holds case text.")

    if not parsed.cases_dir.is_dir():
        print(f"Cases folder not found: {parsed.cases_dir}", file=sys.stderr)
        return 2

    settings = AuditSettings(mask=mask_settings(parsed.mask))
    parsed.out_dir.mkdir(parents=True, exist_ok=True)
    label = settings.file_label

    if parsed.check_gold_independence:
        result = check_gold_independence(parsed.cases_dir, parsed.gold_dir, settings)
        (parsed.out_dir / f"gold_independence_{label}.json").write_text(json.dumps(result, indent=2) + "\n")
        (parsed.out_dir / f"gold_independence_{label}.md").write_text(independence_markdown(result))
        print(independence_markdown(result))
        return 0

    cases = [load_case(path) for path in sorted(parsed.cases_dir.glob("*.json"))]
    golds: dict[str, GoldEvaluationData] = {}

    if parsed.gold_dir is not None:
        for case in cases:
            path = parsed.gold_dir / f"{case.case_id}.json"

            if path.is_file():
                golds[case.case_id] = load_gold(path)

    report, snippets = audit_cases(cases, golds, settings)
    counts_md = parsed.out_dir / f"leakage_audit_{label}.md"
    snippets_md = parsed.out_dir / f"leakage_snippets_{label}_DO_NOT_SHARE.md"
    (parsed.out_dir / f"leakage_audit_{label}.json").write_text(json.dumps(report, indent=2) + "\n")
    counts_md.write_text(report_markdown(report))
    snippets_md.write_text(snippets_markdown(snippets))
    print(f"Audited {len(cases)} cases. Counts: {counts_md}")
    print(f"Snippets (do not share): {snippets_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
