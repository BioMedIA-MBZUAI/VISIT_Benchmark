#!/usr/bin/env python3
"""IDA download lists for the MRI model: the original T1 behind each index scan, and the PTIDs.

Two commands:

    python -m mri_model.download_lists download-list ...   the IDA download list
    python -m mri_model.download_lists ptid-list ...                 the PTIDs for the IDA search

Both write only outside the repository (they hold RIDs, image IDs or PTIDs) and
refuse an output path inside it. Sections:

1. the rule that finds the original acquisition of an index scan (also used
   by the case builder and run_qiu.py);
2. download-list;
3. ptid-list.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adni_agent.session import load_case, load_gold


# ============================================================================
# 1. The original acquisition of an index scan
#
# Find the original T1 acquisition behind each case's index scan.
#
# The MRI-features tool uses a UCSFFSX7 row, whose IMAGEUID is often a
# processed image (ADNI2/GO "MT1; GradWarp; N3m"). The Qiu model needs the
# original acquisition of that same scan. UCSFFSX7 has no series ID, so the
# link goes through the older FreeSurfer tables (IMAGEUID + LONIUID, the LONI
# series ID) and MRIQC (one row per original series image: LONIImage +
# LONISeries).
#
# The rule was fixed before any model output. The first method that applies is
# used and recorded:
#
# 1. already_original: the IMAGEUID is an MRIQC LONIImage.
# 2. series_chain: IMAGEUID -> LONIUID from UCSFFSX51, then UCSFFSX6 ->
#    MRIQC rows of that series -> exactly one T1 image.
# 2b. ida_source_description (only with an IDA search export): IDA lists the
#    index image as Pre-processed with a description "... <- <source>"; the one
#    Original that day whose description is <source> is the match. If IDA
#    lists the index image itself as Original, it is already_original.
# 3. same_session_unique: exactly one T1 original for the participant on
#    INDEX_MRI_DATE.
# 4. same_session_tie: several; decided by "not a repeat", then the better
#    SeriesQC, then the lowest image ID.
# 5. missing_image: nothing found.
#
# Methods 1, 2 and 2b must also agree on participant and date (else
# failed_consistency, and matching goes on to method 3). A series with
# SeriesQC = fail is never chosen. T1 means MRIQC SeriesType == "T1w" (the
# dictionary's code for T1-weighted structural scans). SeriesChosen is not used:
# the dictionary gives it only as a yes/no flag for using a series (0 no, 1 yes),
# not as the series chosen for processing.
# ============================================================================


METHOD_ALREADY_ORIGINAL = "already_original"
METHOD_SERIES_CHAIN = "series_chain"
METHOD_IDA_SOURCE = "ida_source_description"
METHOD_SAME_SESSION_UNIQUE = "same_session_unique"
METHOD_SAME_SESSION_TIE = "same_session_tie"
METHOD_MISSING_IMAGE = "missing_image"
METHODS = (
    METHOD_ALREADY_ORIGINAL,
    METHOD_SERIES_CHAIN,
    METHOD_IDA_SOURCE,
    METHOD_SAME_SESSION_UNIQUE,
    METHOD_SAME_SESSION_TIE,
    METHOD_MISSING_IMAGE,
)
EXACT_METHODS = (METHOD_ALREADY_ORIGINAL, METHOD_SERIES_CHAIN, METHOD_IDA_SOURCE)
SAME_SESSION_METHODS = (METHOD_SAME_SESSION_UNIQUE, METHOD_SAME_SESSION_TIE)

TIE_NOT_REPEAT = "not_repeat"
TIE_SERIES_QC = "series_qc"
TIE_LOWEST_IMAGE_ID = "lowest_image_id"
TIE_STEPS = (TIE_NOT_REPEAT, TIE_SERIES_QC, TIE_LOWEST_IMAGE_ID)

# The order in which the older FreeSurfer tables supply the series ID.
SERIES_TABLES = ("UCSFFSX51", "UCSFFSX6")

T1_SERIES_TYPE = "T1w"
# "-R" only as its own token, so "MP-RAGE" is not a repeat but "MPRAGE-R" is.
REPEAT_PATTERN = re.compile(r"REPEAT|MPR-R|-R\b", re.IGNORECASE)
SERIES_QC_PASS = "1"
SERIES_QC_FAIL = "4"

# The download list.
DOWNLOAD_COLUMNS = (
    "case_id",
    "rid",
    "index_scan_date",
    "index_image_id",
    "original_image_id",
    "method",
    "tie_step",
)

MISSING_IDS = {"", "NAN", "NONE", "NA", "-1", "-4"}


def normalize_id(value: Any) -> str | None:
    """Image or series ID text for comparing, or None when missing.

    Strips whitespace, one leading "I" or "S", a trailing ".0" and leading
    zeros; empty, NaN, -1 and -4 are missing.
    """

    if value is None:
        return None

    text = str(value).strip()

    if text[:1] in {"I", "i", "S", "s"} and text[1:2].isdigit():
        text = text[1:]

    if text.endswith(".0"):
        text = text[:-2]

    if text.upper() in MISSING_IDS:
        return None

    return str(int(text)) if text.isdigit() else text


def participant_rid(value: Any) -> str | None:
    """RID from an ADNI participant ID ("SSS_S_PPPP") or a plain RID."""

    text = str(value or "").strip()

    if "_S_" in text.upper():
        text = re.split(r"_S_", text, flags=re.IGNORECASE)[-1]

    if text.endswith(".0"):
        text = text[:-2]

    return str(int(text)) if text.isdigit() else None


def scan_date(value: Any) -> str | None:
    """ISO date from the formats in the MRI tables (incl. YYYYMMDD)."""

    text = str(value or "").strip()

    for date_format in ("%Y-%m-%d", "%Y%m%d", "%m/%d/%Y", "%m/%d/%y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, date_format).date().isoformat()
        except ValueError:
            continue

    return None


def series_qc_code(value: Any) -> str | None:
    text = str(value or "").strip()
    text = text[:-2] if text.endswith(".0") else text
    return text or None


@dataclass(frozen=True)
class MRIQCImage:
    image_id: str
    series_id: str | None
    rid: str | None
    study_date: str | None
    series_type: str
    description: str
    series_qc: str | None = None

    @property
    def is_t1(self) -> bool:
        return self.series_type.strip().lower() == T1_SERIES_TYPE.lower()

    @property
    def is_repeat(self) -> bool:
        return bool(REPEAT_PATTERN.search(self.description))

    @property
    def qc_failed(self) -> bool:
        return self.series_qc == SERIES_QC_FAIL

    @property
    def qc_rank(self) -> int:
        # Pass over not assessed (or no SeriesQC column); fails never get here.
        return 1 if self.series_qc == SERIES_QC_PASS else 0

    @property
    def sort_key(self) -> tuple[int, Any]:
        return (0, int(self.image_id)) if self.image_id.isdigit() else (1, self.image_id)


def mriqc_images(rows: Iterable[dict[str, str]]) -> list[MRIQCImage]:
    """MRIQC rows with upper-cased column names (as read_csv_rows gives)."""

    images = []

    for row in rows:
        if "SERIESTYPE" not in row:
            raise ValueError("The MRIQC table has no SeriesType column.")

        image_id = normalize_id(row.get("LONIIMAGE") or row.get("IMAGE_ID"))

        if image_id is None:
            continue

        images.append(
            MRIQCImage(
                image_id=image_id,
                series_id=normalize_id(row.get("LONISERIES")),
                rid=participant_rid(row.get("PARTICIPANTID")),
                study_date=scan_date(row.get("STUDYDATE")),
                series_type=str(row.get("SERIESTYPE") or ""),
                description=str(row.get("SERIESDESCRIPTION") or ""),
                series_qc=series_qc_code(row.get("SERIESQC")),
            )
        )

    return images


IDA_COLUMNS = ("SUBJECT ID", "STUDY DATE", "DESCRIPTION", "TYPE", "IMAGE ID")
IDA_ORIGINAL = "original"
IDA_PROCESSED = "pre-processed"


def same_description(left: str, right: str) -> bool:
    return " ".join(left.split()).upper() == " ".join(right.split()).upper()


@dataclass(frozen=True)
class IDAImage:
    """One row of an IDA advanced-search export."""

    image_id: str
    rid: str | None
    study_date: str | None
    description: str
    image_type: str

    @property
    def is_original(self) -> bool:
        return self.image_type.strip().lower() == IDA_ORIGINAL

    @property
    def source_description(self) -> str | None:
        """For "MT1; GradWarp; N3m <- MPRAGE Repeat": "MPRAGE Repeat"."""

        if self.image_type.strip().lower() != IDA_PROCESSED or "<-" not in self.description:
            return None

        return self.description.rsplit("<-", 1)[1].strip() or None


def ida_images(rows: Iterable[dict[str, str]]) -> list[IDAImage]:
    """IDA rows with upper-cased column names; duplicates across files are merged."""

    images: dict[str, IDAImage] = {}

    for row in rows:
        missing = [column for column in IDA_COLUMNS if column not in row]

        if missing:
            raise ValueError(
                f"The IDA search export has no {', '.join(missing)} column; tick "
                "'Display in result' for it in IDA Advanced Search and export again."
            )

        image_id = normalize_id(row["IMAGE ID"])

        if image_id is None:
            continue

        image = IDAImage(
            image_id=image_id,
            rid=participant_rid(row["SUBJECT ID"]),
            study_date=scan_date(row["STUDY DATE"]),
            description=str(row["DESCRIPTION"] or ""),
            image_type=str(row["TYPE"] or ""),
        )

        if images.get(image_id, image) != image:
            raise ValueError("The IDA search exports list one image ID with different details.")

        images[image_id] = image

    return list(images.values())


@dataclass(frozen=True)
class SeriesTable:
    """image ID -> the series IDs one FreeSurfer table gives for it."""

    name: str
    rows: int
    has_series_column: bool
    series_by_image: dict[str, frozenset[str]]


def series_table(name: str, rows: list[dict[str, str]]) -> SeriesTable:
    if rows and "IMAGEUID" not in rows[0]:
        raise ValueError(f"The {name} table has no IMAGEUID column.")

    has_series = bool(rows) and "LONIUID" in rows[0]
    collected: dict[str, set[str]] = defaultdict(set)

    for row in rows if has_series else []:
        image_id = normalize_id(row.get("IMAGEUID"))
        series_id = normalize_id(row.get("LONIUID"))

        if image_id is not None and series_id is not None:
            collected[image_id].add(series_id)

    return SeriesTable(
        name=name,
        rows=len(rows),
        has_series_column=has_series,
        series_by_image={key: frozenset(value) for key, value in collected.items()},
    )


@dataclass
class Match:
    method: str
    original_image_id: str | None = None
    tie_step: str | None = None
    no_index_image_id: bool = False
    # The method whose match failed the participant/date check.
    failed_consistency: str | None = None
    already_original_not_t1: bool = False
    series_source: str | None = None
    series_conflict: bool = False
    series_in_mriqc: bool | None = None
    t1_in_series: int | None = None
    already_original_from_ida: bool = False
    ida_index_image_listed: bool | None = None
    ida_source_originals: int | None = None
    qc_fail_excluded: bool = False
    notes: list[str] = field(default_factory=list)


class OriginalScanFinder:
    def __init__(
        self,
        images: list[MRIQCImage],
        tables: list[SeriesTable],
        ida: list[IDAImage] | None = None,
    ) -> None:
        self.by_image: dict[str, MRIQCImage] = {}
        self.by_series: dict[str, list[MRIQCImage]] = defaultdict(list)
        self.by_session: dict[tuple[str | None, str | None], list[MRIQCImage]] = defaultdict(list)

        for image in images:
            if image.image_id in self.by_image:
                raise ValueError("MRIQC lists the same LONIImage twice.")

            self.by_image[image.image_id] = image

            if image.series_id is not None:
                self.by_series[image.series_id].append(image)

            self.by_session[(image.rid, image.study_date)].append(image)

        self.ida_by_image = {image.image_id: image for image in ida or []}
        self.ida_by_session: dict[tuple[str | None, str | None], list[IDAImage]] = defaultdict(list)

        for image in ida or []:
            self.ida_by_session[(image.rid, image.study_date)].append(image)

        order = {name: position for position, name in enumerate(SERIES_TABLES)}
        self.tables = sorted(tables, key=lambda table: order[table.name])

    def series_for(self, image_id: str) -> tuple[str | None, str | None, bool]:
        """(series ID, table that supplied it, conflict across/within tables)."""

        chosen: tuple[str | None, str | None] = (None, None)
        seen: set[str] = set()

        for table in self.tables:
            values = table.series_by_image.get(image_id, frozenset())
            seen |= values

            # A table that gives one image two series is ambiguous; skip it.
            if len(values) == 1 and chosen[0] is None:
                chosen = (next(iter(values)), table.name)

        return chosen[0], chosen[1], len(seen) > 1

    def _never_chosen(self, image_id: str) -> bool:
        """A series with SeriesQC = fail in MRIQC."""

        listed = self.by_image.get(image_id)
        return listed is not None and listed.qc_failed

    def _match_ida(self, match: Match, image_id: str, rid: str | None, index_date: str | None) -> bool:
        """Method 2b; True when it matched (match is filled in)."""

        listed = self.ida_by_image.get(image_id)
        match.ida_index_image_listed = listed is not None

        if listed is None:
            return False

        if listed.rid != rid or listed.study_date != index_date:
            match.failed_consistency = match.failed_consistency or METHOD_IDA_SOURCE
            return False

        if listed.is_original:
            if self._never_chosen(listed.image_id):
                match.qc_fail_excluded = True
                return False

            match.method = METHOD_ALREADY_ORIGINAL
            match.original_image_id = listed.image_id
            match.already_original_from_ida = True
            return True

        source = listed.source_description

        if source is None:
            return False

        originals = [
            image
            for image in self.ida_by_session.get((rid, index_date), [])
            if image.is_original and same_description(image.description, source)
        ]

        if any(self._never_chosen(image.image_id) for image in originals):
            match.qc_fail_excluded = True
            originals = [image for image in originals if not self._never_chosen(image.image_id)]

        match.ida_source_originals = len(originals)

        if len(originals) != 1:
            return False

        match.method = METHOD_IDA_SOURCE
        match.original_image_id = originals[0].image_id
        return True

    def match(self, rid: Any, index_date: Any, index_image_id: Any) -> Match:
        rid = participant_rid(rid)
        index_date = scan_date(index_date)
        image_id = normalize_id(index_image_id)

        if image_id is None:
            return Match(METHOD_MISSING_IMAGE, no_index_image_id=True)

        match = Match(METHOD_MISSING_IMAGE)

        def consistent(image: MRIQCImage) -> bool:
            return image.rid == rid and image.study_date == index_date

        original = self.by_image.get(image_id)

        if original is not None:
            match.already_original_not_t1 = not original.is_t1

            if original.qc_failed:
                match.qc_fail_excluded = True
            elif consistent(original):
                match.method = METHOD_ALREADY_ORIGINAL
                match.original_image_id = original.image_id
                return match
            else:
                match.failed_consistency = METHOD_ALREADY_ORIGINAL
        else:
            series, source, conflict = self.series_for(image_id)
            match.series_source = source
            match.series_conflict = conflict

            if series is not None:
                in_series = self.by_series.get(series, [])
                match.series_in_mriqc = bool(in_series)

                if any(image.qc_failed for image in in_series):
                    match.qc_fail_excluded = True

                t1 = [image for image in in_series if image.is_t1 and not image.qc_failed]

                if in_series:
                    match.t1_in_series = len(t1)

                if len(t1) == 1:
                    if consistent(t1[0]):
                        match.method = METHOD_SERIES_CHAIN
                        match.original_image_id = t1[0].image_id
                        return match

                    match.failed_consistency = METHOD_SERIES_CHAIN

        if self.ida_by_image and self._match_ida(match, image_id, rid, index_date):
            return match

        session = self.by_session.get((rid, index_date), [])

        if any(image.qc_failed and image.is_t1 for image in session):
            match.qc_fail_excluded = True

        candidates = [image for image in session if image.is_t1 and not image.qc_failed]

        if not candidates:
            return match

        if len(candidates) == 1:
            match.method = METHOD_SAME_SESSION_UNIQUE
            match.original_image_id = candidates[0].image_id
            return match

        match.method = METHOD_SAME_SESSION_TIE
        chosen, match.tie_step = break_tie(candidates)
        match.original_image_id = chosen.image_id
        return match


def break_tie(candidates: list[MRIQCImage]) -> tuple[MRIQCImage, str]:
    """Not a repeat, then the better SeriesQC, then the lowest image ID."""

    remaining = [image for image in candidates if not image.is_repeat] or candidates

    if len(remaining) == 1:
        return remaining[0], TIE_NOT_REPEAT

    best = max(image.qc_rank for image in remaining)
    remaining = [image for image in remaining if image.qc_rank == best]

    if len(remaining) == 1:
        return remaining[0], TIE_SERIES_QC

    return min(remaining, key=lambda image: image.sort_key), TIE_LOWEST_IMAGE_ID


def load_finder(
    mriqc: Path,
    series_tables: dict[str, Path | None],
    ida_searches: list[Path] | None = None,
) -> OriginalScanFinder:
    # Lazy: keeps this module importable without the adapter.
    from adni_agent.adni_adapter import read_csv_rows

    tables = [
        series_table(name, read_csv_rows(path))
        for name, path in series_tables.items()
        if path is not None
    ]
    ida_rows = [row for path in ida_searches or [] for row in read_csv_rows(path)]
    return OriginalScanFinder(
        mriqc_images(read_csv_rows(mriqc)),
        tables,
        ida_images(ida_rows) if ida_searches else None,
    )


# ============================================================================
# 2. download-list
#
# Find the original T1 behind each case's index scan and write the IDA download list.
#
# The index scan is the UCSFFSX7 row the case builder already selected for the
# MRI view; it is read from the built case, never selected again. The rule for
# finding its original acquisition is section 1 of this file.
#
# --ida-search adds IDA advanced-search exports (columns Subject ID, Study
# Date, Description, Type, Image ID) for method 2b, ida_source_description.
#
# The download list is written to --out, with counts only printed (per
# diagnosis group and total). It holds RIDs and image IDs: it must be outside
# the repository and is not to be shared.
#
# Example:
#     python -m mri_model.download_lists download-list \
#         --cases-dir $ADNI_WORK_DIR/cases/adni_cases --gold-dir $ADNI_WORK_DIR/cases/adni_gold \
#         --mriqc $ADNI_DATA_DIR/MRIQC.csv \
#         --ucsffsx51 $ADNI_DATA_DIR/UCSFFSX51_11_08_19.csv \
#         --ucsffsx6 $ADNI_DATA_DIR/UCSFFSX6.csv \
#         --ida-search $ADNI_WORK_DIR/mri/idaSearch.csv --out $ADNI_WORK_DIR/mri/download_list.csv
# ============================================================================


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("CN", "MCI", "Dementia")
NO_GOLD_DIAGNOSIS = "no_gold_diagnosis"
TOTAL = "total"


def inside_repository(path: Path, root: Path = PROJECT_ROOT) -> bool:
    resolved = path.expanduser().resolve()
    return resolved == root or root in resolved.parents


def rid_from_case_id(case_id: str) -> str:
    if not case_id.startswith("adni_"):
        raise ValueError("Case IDs must look like adni_<RID>.")

    return case_id.removeprefix("adni_")


def index_scan(case: Any) -> tuple[str | None, Any]:
    """(scan date, image ID) of the scan the MRI view uses."""

    mri = case.tool_data.mri_features or {}
    return mri.get("morphometry_date"), mri.get("image_uid")


class Tally:
    """metric -> diagnosis group -> count."""

    def __init__(self) -> None:
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.groups: set[str] = set(GROUPS)

    def add(self, metric: str, group: str) -> None:
        self.groups.add(group)
        self.counts[metric][group] += 1

    def table(self, metrics: list[str]) -> dict[str, dict[str, int]]:
        groups = [*GROUPS, *sorted(self.groups - set(GROUPS))]
        return {
            metric: {
                **{group: self.counts[metric][group] for group in groups},
                TOTAL: sum(self.counts[metric].values()),
            }
            for metric in metrics
        }


def tally_match(tally: Tally, match: Match, group: str) -> None:
    tally.add("cases", group)
    tally.add(match.method, group)

    if match.method in EXACT_METHODS:
        tally.add("exact_match", group)
    elif match.method in SAME_SESSION_METHODS:
        tally.add("same_session", group)

    if match.tie_step:
        tally.add(f"{METHOD_SAME_SESSION_TIE}:{match.tie_step}", group)

    if match.no_index_image_id:
        tally.add("no_index_image_id", group)

    if match.failed_consistency:
        tally.add(f"failed_consistency:{match.failed_consistency}", group)

    if match.already_original_from_ida:
        tally.add("already_original_from:ida_search", group)

    if match.ida_index_image_listed is not None:
        tally.add(f"ida_lists_index_image:{'yes' if match.ida_index_image_listed else 'no'}", group)

    if match.ida_source_originals is not None:
        bucket = ">1" if match.ida_source_originals > 1 else str(match.ida_source_originals)
        tally.add(f"ida_source_originals_that_day:{bucket}", group)

    if match.already_original_not_t1:
        tally.add("already_original_series_type_not_t1w", group)

    if match.series_source:
        tally.add(f"series_from:{match.series_source}", group)

    if match.series_conflict:
        tally.add("series_conflict_across_tables", group)

    if match.series_in_mriqc is False:
        tally.add("series_not_in_mriqc", group)

    if match.t1_in_series is not None:
        bucket = ">1" if match.t1_in_series > 1 else str(match.t1_in_series)
        tally.add(f"t1w_images_in_series:{bucket}", group)

    if match.qc_fail_excluded:
        tally.add("series_qc_fail_excluded", group)


TALLY_METRICS = [
    "cases",
    *METHODS,
    *(f"{METHOD_SAME_SESSION_TIE}:{step}" for step in TIE_STEPS),
    "exact_match",
    "same_session",
    "no_index_image_id",
    *(f"failed_consistency:{method}" for method in EXACT_METHODS),
    "already_original_from:ida_search",
    "ida_lists_index_image:yes",
    "ida_lists_index_image:no",
    "ida_source_originals_that_day:0",
    "ida_source_originals_that_day:1",
    "ida_source_originals_that_day:>1",
    "already_original_series_type_not_t1w",
    *(f"series_from:{name}" for name in SERIES_TABLES),
    "series_conflict_across_tables",
    "series_not_in_mriqc",
    "t1w_images_in_series:0",
    "t1w_images_in_series:1",
    "t1w_images_in_series:>1",
    "series_qc_fail_excluded",
]


def match_cases(
    cases_dir: Path,
    gold_dir: Path | None,
    finder: OriginalScanFinder,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tally = Tally()
    date_source: Counter[str] = Counter()
    date_differs = 0

    for path in sorted(cases_dir.glob("*.json")):
        case = load_case(path)
        gold = None

        if gold_dir is not None and (gold_dir / path.name).is_file():
            gold = load_gold(gold_dir / path.name)

        group = (gold.gold_cognitive_state if gold else None) or NO_GOLD_DIAGNOSIS
        case_scan_date, image_id = index_scan(case)
        rid = rid_from_case_id(case.case_id)

        # The consistency check uses the cohort's INDEX_MRI_DATE; without it,
        # the selected scan's own date.
        if gold is not None and gold.index_mri_date:
            index_date = gold.index_mri_date
            date_source["cohort_index_mri_date"] += 1

            if case_scan_date and scan_date(case_scan_date) != scan_date(index_date):
                date_differs += 1
        else:
            index_date = case_scan_date
            date_source["selected_scan_date"] += 1

        match = finder.match(rid, index_date, image_id)
        tally_match(tally, match, group)
        rows.append(
            {
                "case_id": case.case_id,
                "rid": rid,
                "index_scan_date": scan_date(index_date) or index_date,
                "index_image_id": image_id,
                "original_image_id": match.original_image_id,
                "method": match.method,
                "tie_step": match.tie_step,
            }
        )

    summary = {
        "counts": tally.table(TALLY_METRICS),
        "index_date_source": dict(sorted(date_source.items())),
        "index_mri_date_differs_from_selected_scan_date": date_differs,
        "tables": {
            "mriqc_images": len(finder.by_image),
            "ida_search_images": len(finder.ida_by_image),
            "series_tables": {
                table.name: {"rows": table.rows, "has_loniuid_column": table.has_series_column}
                for table in finder.tables
            },
        },
    }
    return rows, summary


def write_rows(rows: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DOWNLOAD_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def download_list_main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mri_model.download_lists download-list",
                                     description="Find the original T1 behind each case's index scan and write the IDA download list.")
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--gold-dir", type=Path, default=None,
                        help="Gold folder: diagnosis groups and INDEX_MRI_DATE.")
    parser.add_argument("--mriqc", type=Path, required=True, help="MRIQC table.")
    parser.add_argument("--ucsffsx51", type=Path, default=None)
    parser.add_argument("--ucsffsx6", type=Path, default=None)
    parser.add_argument("--ida-search", type=Path, action="append", default=[],
                        help="IDA advanced-search export (repeatable), for ida_source_description.")
    parser.add_argument("--out", type=Path, required=True,
                        help="download_list.csv; must be outside the repository.")
    parsed = parser.parse_args(arguments)

    if inside_repository(parsed.out):
        parser.error(f"{parsed.out} must be outside the repository: it holds RIDs and image IDs.")

    if not parsed.cases_dir.is_dir():
        parser.error(f"cases folder not found: {parsed.cases_dir}")

    tables = {"UCSFFSX51": parsed.ucsffsx51, "UCSFFSX6": parsed.ucsffsx6}

    for path in (parsed.mriqc, *tables.values(), *parsed.ida_search):
        if path is not None and not path.is_file():
            parser.error(f"table not found: {path}")

    finder = load_finder(parsed.mriqc, tables, parsed.ida_search)
    rows, summary = match_cases(parsed.cases_dir, parsed.gold_dir, finder)

    write_rows(rows, parsed.out.expanduser())
    print(f"Wrote the download list to {parsed.out} (do not share).")

    print("Counts only:")
    print(json.dumps(summary, indent=2))
    return 0


# ============================================================================
# 3. ptid-list
#
# Write the participant IDs (PTIDs) of the built cases for an IDA search.
#
# Case files name the participant only by RID (case ID adni_<RID>); the PTID
# (SSS_S_PPPP, site and RID) comes from --ptid-table: any ADNI table with RID
# and PTID columns (ROSTER, PTDEMOG, REGISTRY, DXSUM, ADNIMERGE, the cohort
# file) or MRIQC, whose ParticipantID is the PTID. Several tables can be given;
# they must agree. A PTID is used only when its PPPP part is the case's RID.
#
# Two files go to --out-dir (outside the repository; they hold PTIDs, do not
# share): ptids_ida_search.txt, one comma-separated line for the IDA Advanced
# Search "Subject ID" field, and ptids.txt, one PTID per line. Both are sorted.
# Only counts are printed (per diagnosis group, from --gold-dir).
#
# Example:
#     python -m mri_model.download_lists ptid-list \
#         --cases-dir $ADNI_WORK_DIR/cases/adni_cases --gold-dir $ADNI_WORK_DIR/cases/adni_gold \
#         --ptid-table $ADNI_DATA_DIR/MRIQC.csv --out-dir $ADNI_WORK_DIR/mri
# ============================================================================


PTID_PATTERN = re.compile(r"^\d{3}_S_\d{4,5}$")
COMMA_FILE = "ptids_ida_search.txt"
LINES_FILE = "ptids.txt"
# Outputs go under $ADNI_WORK_DIR (default adni/work, git-ignored).
DEFAULT_OUT_DIR = Path(os.environ.get("ADNI_WORK_DIR") or Path(__file__).resolve().parents[1] / "work") / "mri"
METRICS = ["cases", "ptid_found", "no_ptid_in_tables"]


def ptids_from_rows(rows: Iterable[dict[str, str]]) -> dict[str, set[str]]:
    """RID -> PTIDs, from rows with upper-cased column names.

    Uses RID + PTID columns, or MRIQC's PARTICIPANTID (the RID is its PPPP
    part). A PTID whose PPPP part is not the row's RID is an error.
    """

    found: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        if "PTID" in row and "RID" in row:
            ptid = str(row["PTID"] or "").strip()
            rid = participant_rid(row["RID"])
        elif "PARTICIPANTID" in row:
            ptid = str(row["PARTICIPANTID"] or "").strip()
            rid = participant_rid(ptid)
        else:
            raise ValueError(
                "A --ptid-table has neither RID and PTID columns nor a ParticipantID "
                f"column; its columns are: {', '.join(sorted(row))}."
            )

        if not PTID_PATTERN.match(ptid) or rid is None:
            continue

        if participant_rid(ptid) != rid:
            raise ValueError("A --ptid-table row has a PTID whose participant part is not its RID.")

        found[rid].add(ptid)

    return found


def load_ptids(paths: list[Path]) -> dict[str, set[str]]:
    from adni_agent.adni_adapter import read_csv_rows

    merged: dict[str, set[str]] = defaultdict(set)

    for path in paths:
        for rid, ptids in ptids_from_rows(read_csv_rows(path)).items():
            merged[rid] |= ptids

    return merged


def collect(cases_dir: Path, gold_dir: Path | None, ptids: dict[str, set[str]]) -> tuple[list[str], Tally]:
    tally = Tally()
    chosen: set[str] = set()

    for path in sorted(cases_dir.glob("*.json")):
        case = load_case(path)
        gold_path = gold_dir / path.name if gold_dir is not None else None
        gold = load_gold(gold_path) if gold_path is not None and gold_path.is_file() else None
        group = (gold.gold_cognitive_state if gold else None) or NO_GOLD_DIAGNOSIS
        rid = participant_rid(rid_from_case_id(case.case_id))
        tally.add("cases", group)
        options = ptids.get(rid, set())

        if len(options) > 1:
            raise ValueError("The --ptid-table files give one participant two different PTIDs.")

        if options:
            tally.add("ptid_found", group)
            chosen |= options
        else:
            tally.add("no_ptid_in_tables", group)

    return sorted(chosen), tally


def write_lists(ptids: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / COMMA_FILE).write_text(",".join(ptids) + "\n", encoding="utf-8")
    (out_dir / LINES_FILE).write_text("".join(f"{ptid}\n" for ptid in ptids), encoding="utf-8")


def ptid_list_main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mri_model.download_lists ptid-list",
                                     description='Write the participant IDs (PTIDs) of the built cases for an IDA search.')
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--gold-dir", type=Path, default=None, help="Only for counts by diagnosis group.")
    parser.add_argument("--ptid-table", type=Path, action="append", required=True,
                        help="Table with RID and PTID (ROSTER, PTDEMOG, ...) or MRIQC; repeatable.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help=f"Outside the repository (default {DEFAULT_OUT_DIR}).")
    parsed = parser.parse_args(arguments)
    out_dir = parsed.out_dir.expanduser()

    if inside_repository(out_dir):
        parser.error("--out-dir must be outside the repository: the lists hold PTIDs.")

    if not parsed.cases_dir.is_dir():
        parser.error(f"cases folder not found: {parsed.cases_dir}")

    for path in parsed.ptid_table:
        if not path.is_file():
            parser.error(f"table not found: {path}")

    ptids, tally = collect(parsed.cases_dir, parsed.gold_dir, load_ptids(parsed.ptid_table))
    write_lists(ptids, out_dir)
    missing = tally.table(["no_ptid_in_tables"])["no_ptid_in_tables"]["total"]
    print(f"Wrote {COMMA_FILE} and {LINES_FILE} ({len(ptids)} PTIDs) to {parsed.out_dir} (do not share).")
    print("Counts only:")
    print(json.dumps({"counts": tally.table(METRICS), "unique_ptids_written": len(ptids)}, indent=2))

    if missing:
        print(f"{missing} case(s) have no PTID in the given tables: add a table with RID and PTID "
              "(ROSTER or PTDEMOG) with another --ptid-table.")
        return 1

    return 0


COMMANDS = {"download-list": download_list_main, "ptid-list": ptid_list_main}


def main(arguments: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if arguments is None else arguments)

    usage = ("usage: python -m mri_model.download_lists {download-list,ptid-list} [flags]\n"
             "  download-list  the original T1 of each index scan and the IDA download list\n"
             "  ptid-list      the PTIDs of the built cases for the IDA search")

    if arguments[:1] in (["-h"], ["--help"]):
        print(usage)
        return 0

    if not arguments or arguments[0] not in COMMANDS:
        print(usage, file=sys.stderr)
        return 2

    return COMMANDS[arguments[0]](arguments[1:])


if __name__ == "__main__":
    raise SystemExit(main())
