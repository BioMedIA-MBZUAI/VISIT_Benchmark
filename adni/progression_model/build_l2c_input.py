#!/usr/bin/env python3
"""Build the L2C-FNN input table: every case, call and input variant.

Runs in the repository environment, with the adapter's own readers, missing
codes and QC rules. run_l2c.py then runs the model on the table in the
Python 3.8 environment.

One participant's rows, all dated on or before the index date:

* Prior rows: one per DXSUM diagnosis visit before the index visit that is
  not the index visit under the adapter's rule (another visit code, more than
  30 days before, and not a screening row up to 90 days before a baseline
  index). Rows with one visit code are one visit (the latest updated); a
  screening diagnosis up to 90 days before a baseline diagnosis is that
  baseline visit, as in ADNIMERGE; rows on one date are one visit.
* MMSE and CDR global of a prior row: the best row by the adapter's
  same-visit rule (same visit code at any gap, screening up to 90 days before
  baseline, or within 30 days), never a row the index view uses and never
  one already used by another prior row.
* Scans: non-failed UCSFFSX7 scans older than the index scan (the adapter's
  prior-MRI rule). Best-ranked first (not failed, not flagged, most recent),
  each scan goes to the prior row with its visit code, else to the nearest
  prior row within 182 days without a scan (the authors' 6-month rule);
  leftover scans become MRI-only rows (DX, MMSE and CDR missing). Rows on one
  date are merged; a second scan for one date is dropped and counted.
* Index row: dated at the index date. MMSE, CDR and volumes come from the
  case's agent-visible index view; the scan is the adapter's index scan.
* DX: prior rows enter with DX missing, so the only diagnosis the model
  receives is the index row's, the call (the current state the agent passes).
* Volumes: hippocampus, fusiform, middle temporal and ICV as the adapter maps
  them (with its regional QC blanking); Ventricles = lateral + inferior
  lateral, both sides (Table S5), blanked when VENTQC fails; WholeBrain = the
  25 Table S5 columns, missing if any is missing, no regional QC.
* Constants on every row, from the case: education and sex
  (patient_visible), APOE e4 count (tool_data.genetics) and marital status
  (tool_data.demographics, the adapter's label, which the authors'
  ADNI_marriage_conv reads). Age: the cohort's INDEX_AGE plus days / 365.25.

Every (case, call, variant) is one pseudo-participant with a
numeric ID. ``build_timeline`` returns a participant's rows up to a date and
does not depend on calls or variants.

Outputs:
  --input-table  rows in the authors' format. Holds dates and values: it must
                 be outside any git repository.
  --map          pseudo_id -> case_id, call, variant, history (always
                 current_only, the key the results are stored under). Holds
                 case IDs: outside any git repository.
  --report-dir   l2c_input_report.json and .md, counts only.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adni_agent.adni_adapter import (  # noqa: E402
    COGNITIVE_FIELDS,
    DAYS_PER_MONTH,
    DEFAULT_LOOKBACK_MONTHS,
    MARITAL_STATUS_CODES,
    SCREENING_WINDOW_DAYS,
    ADNIDataAdapter,
    CohortIndex,
    SourceRow,
    normalize_rid,
    normalized_cohort_row,
    parse_adni_date,
    read_csv_rows,
    typed_value,
    visit_code,
    visit_month,
)
from adni_agent.session import load_case  # noqa: E402
from adni_agent.progression_model import (  # noqa: E402
    CALLS,
    CURRENT_ONLY,
    DX_CODES,
    INPUT_VARIANTS,
    NO_MMSE_CDR,
)
from adni_agent.schemas import AgentCase  # noqa: E402


DAYS_PER_YEAR = 365.25  # the cohort tool's age rule
SCAN_MERGE_DAYS = 182  # the authors' 6-month MRI-to-visit rule
SCORE_COLUMNS = {"mmse": ("mmse", "mmse"), "cdr": ("cdr", "cdr_global")}

# Model input -> the adapter's mapped measure (its regional QC included).
ADAPTER_VOLUMES = {
    "Hippocampus": "hippocampal_volume_mm3",
    "Fusiform": "fusiform_volume_mm3",
    "MidTemp": "middle_temporal_volume_mm3",
    "ICV": "intracranial_volume_mm3",
}
LATERAL_VENTRICLES = "ventricular_volume_mm3"  # ST37SV + ST96SV
INFERIOR_LATERAL_VENTRICLE_COLUMNS = ("ST30SV", "ST89SV")
VENTRICLE_QC_COLUMN = "VENTQC"

# Table S5 WholeBrain, from FreeSurfer's aseg.stats volumes. No brainstem,
# ventricles, CSF, choroid plexus or vessel.
WHOLE_BRAIN_COLUMNS = (
    "ST128SV",  # WMHypoIntensities
    "ST17SV", "ST76SV",  # Left/Right CerebellumCortex
    "ST18SV", "ST77SV",  # Left/Right CerebellumWM
    "ST61SV", "ST120SV",  # Left/Right Thalamus (FS6 Thalamus-Proper)
    "ST16SV", "ST75SV",  # Left/Right Caudate
    "ST53SV", "ST112SV",  # Left/Right Putamen
    "ST42SV", "ST101SV",  # Left/Right Pallidum
    "ST29SV", "ST88SV",  # Left/Right Hippocampus
    "ST12SV", "ST71SV",  # Left/Right Amygdala
    "ST11SV", "ST70SV",  # Left/Right AccumbensArea
    "ST65SV", "ST124SV",  # Left/Right VentralDC
    "ST147SV", "ST148SV",  # Left/Right CorticalGM (lh/rhCortexVol)
    "ST150SV", "ST151SV",  # Left/Right CorticalWM (lh/rhCerebralWhiteMatterVol)
)

VOLUME_INPUTS = ("Hippocampus", "Fusiform", "MidTemp", "Ventricles", "ICV", "WholeBrain")

# Regional QC flags and the raw columns of model inputs each can blank.
QC_MODEL_COLUMNS = {
    "HIPPOQC": ("ST29SV", "ST88SV", "ST26CV", "ST85CV"),
    "TEMPQC": ("ST26CV", "ST85CV", "ST40CV", "ST99CV"),
    "VENTQC": ("ST37SV", "ST96SV", *INFERIOR_LATERAL_VENTRICLE_COLUMNS),
}

# FreeSurfer consistency checks on every scan used.
CORTEX_CHECK = "cortex_hemispheres_sum_to_total"  # ST147SV + ST148SV = ST149SV
WHITE_MATTER_CHECK = "white_matter_hemispheres_sum_to_total"  # ST150SV + ST151SV = ST152SV
TOTAL_GRAY_CHECK = "total_gray_is_cortex_subcortical_cerebellar"  # ST154SV ~ ST149+ST153+ST17+ST76
FREESURFER_CHECKS = (CORTEX_CHECK, WHITE_MATTER_CHECK, TOTAL_GRAY_CHECK)
CHECK_ABSOLUTE_TOLERANCE = 1.0  # mm3
CHECK_RELATIVE_TOLERANCE = 0.01
NEARLY_ALL = 0.99  # below this share of computable scans, stop before the precompute

INPUT_COLUMNS = (
    "RID", "VISCODE", "Month_bl", "EXAMDATE", "PTEDUCAT", "PTGENDER", "APOE", "PTMARRY",
    "MMSE", "DX", "CDR", "Hippocampus", "Fusiform", "MidTemp", "Ventricles", "ICV",
    "WholeBrain", "AGE", "curr_age", "SCANDATE",
)
MAP_COLUMNS = ("pseudo_id", "case_id", "call", "variant", "history")
SEX_CODES = {"Male": 1, "Female": 2}
APOE_ALLELES = frozenset({"2", "3", "4"})

REPORT_JSON = "l2c_input_report.json"
REPORT_MD = "l2c_input_report.md"
ALL_COHORT = "cohort"


# --- values -------------------------------------------------------------------

def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None

    return float(value)


def raw_volume(row: SourceRow, column: str) -> float | None:
    """A volume from the raw text, with the adapter's missing codes."""

    return number(typed_value(row.values.get(column)))


def qc_failed(row: SourceRow, column: str) -> bool:
    return row.values.get(column, "").strip().lower() == "fail"


def whole_brain(row: SourceRow | None) -> float | None:
    if row is None:
        return None

    parts = [raw_volume(row, column) for column in WHOLE_BRAIN_COLUMNS]
    return None if any(part is None for part in parts) else sum(parts)


def ventricles(lateral: float | None, row: SourceRow | None) -> float | None:
    """Lateral plus inferior lateral ventricles; all four sides needed."""

    if row is None or lateral is None or qc_failed(row, VENTRICLE_QC_COLUMN):
        return None

    inferior = [raw_volume(row, column) for column in INFERIOR_LATERAL_VENTRICLE_COLUMNS]
    return None if any(part is None for part in inferior) else lateral + sum(inferior)


def scan_volumes(adapter: ADNIDataAdapter, row: SourceRow) -> dict[str, float | None]:
    mapped, _ = adapter._map_freesurfer(row)
    volumes = {name: number(mapped.get(key)) for name, key in ADAPTER_VOLUMES.items()}
    volumes["Ventricles"] = ventricles(number(mapped.get(LATERAL_VENTRICLES)), row)
    volumes["WholeBrain"] = whole_brain(row)
    return volumes


def apoe_e4_count(genotype: Any) -> int | None:
    if not isinstance(genotype, str):
        return None

    alleles = genotype.strip().split("/")

    if len(alleles) != 2 or not set(alleles) <= APOE_ALLELES:
        return None

    return alleles.count("4")


def case_constants(case: AgentCase) -> dict[str, Any]:
    """Education, sex, APOE e4 count and marital status, from the case."""

    visible = case.patient_visible
    marital = case.tool_data.demographics.get("marital_status")
    return {
        "PTEDUCAT": visible.education_years,
        "PTGENDER": SEX_CODES.get(visible.sex),
        "APOE": apoe_e4_count(case.tool_data.genetics.get("apoe_genotype")),
        "PTMARRY": marital if marital in MARITAL_STATUS_CODES.values() else None,
    }


# --- one participant's timeline -----------------------------------------------

@dataclass
class Timepoint:
    date: date
    kind: str  # "diagnosis", "mri_only" or "index"
    code: str | None = None
    dx: str | None = None
    mmse: float | None = None
    cdr: float | None = None
    scan: SourceRow | None = None
    scan_date: date | None = None
    volumes: dict[str, float | None] = field(default_factory=dict)


@dataclass
class Timeline:
    prior: list[Timepoint]
    index_scan: SourceRow | None
    dropped_scans: int = 0


def _same_code(first: str | None, second: str | None) -> bool:
    if first is None or second is None:
        return False

    return first == second or (
        visit_month(first) is not None and visit_month(first) == visit_month(second)
    )


def is_earlier_visit(adapter: ADNIDataAdapter, row: SourceRow, index_date: date,
                     index_viscode: str | None) -> bool:
    """Before the index and not the index visit by the adapter's rule."""

    row_date = adapter._row_date(row)
    return (
        row_date is not None
        and row_date < index_date
        and adapter._index_visit_rank(row, index_date, index_viscode) in (None, 0)
    )


def diagnosis_visits(adapter: ADNIDataAdapter, rid: str, index_date: date,
                     index_viscode: str | None) -> list[Timepoint]:
    rows = [
        row for row in adapter._rows("dxsum", rid)
        if adapter._diagnosis(row) is not None
        and is_earlier_visit(adapter, row, index_date, index_viscode)
    ]
    by_code: dict[str, list[SourceRow]] = {}
    uncoded: list[SourceRow] = []

    for row in rows:
        code = visit_code(row.values)
        (by_code.setdefault(code, []) if code else uncoded).append(row)

    visits = [adapter._select_latest(group, ("DIAGNOSIS",)) for group in by_code.values()] + uncoded
    baselines = [adapter._row_date(row) for row in visits if visit_month(visit_code(row.values)) == 0]
    visits = [
        row for row in visits
        if not (
            visit_month(visit_code(row.values)) == -1
            and any(0 <= (bl - adapter._row_date(row)).days <= SCREENING_WINDOW_DAYS for bl in baselines)
        )
    ]
    by_date: dict[date, list[SourceRow]] = {}

    for row in visits:
        by_date.setdefault(adapter._row_date(row), []).append(row)

    timepoints = []

    for visit_date, group in sorted(by_date.items()):
        baseline = [row for row in group if visit_month(visit_code(row.values)) == 0]
        chosen = adapter._select_latest(baseline or group, ("DIAGNOSIS",))
        timepoints.append(Timepoint(
            date=visit_date, kind="diagnosis",
            code=visit_code(chosen.values), dx=adapter._diagnosis(chosen),
        ))

    return timepoints


def index_view_rows(adapter: ADNIDataAdapter, rid: str, index_date: date,
                    index_viscode: str | None) -> set[tuple[str, int]]:
    """The cognitive rows the index view uses, by (table, row number)."""

    used = set()

    for table_key in SCORE_COLUMNS:
        row, _ = adapter._select_index_cognitive(table_key, rid, index_date, index_viscode)

        if row is not None:
            used.add((table_key, row.row_number))

    return used


def visit_score(adapter: ADNIDataAdapter, table_key: str, rid: str, visit: Timepoint,
                index_date: date, used: set[tuple[str, int]]) -> float | None:
    """The score at one prior visit by the adapter's same-visit rule."""

    _, measure = SCORE_COLUMNS[table_key]
    columns = list(COGNITIVE_FIELDS[table_key].values())
    best, best_key = None, None

    for row in adapter._rows(table_key, rid):
        row_date = adapter._row_date(row)

        if (table_key, row.row_number) in used or row_date is None or row_date >= index_date:
            continue

        rank = adapter._index_visit_rank(row, visit.date, visit.code)

        if rank is None or rank < 1 or measure not in adapter._map_cognitive(row)[0]:
            continue

        days_before = (visit.date - row_date).days
        key = (rank, -abs(days_before), days_before >= 0, adapter._selection_key(row, columns))

        if best_key is None or key > best_key:
            best, best_key = row, key

    if best is None:
        return None

    used.add((table_key, best.row_number))
    return number(adapter._map_cognitive(best)[0][measure])


def prior_scans(adapter: ADNIDataAdapter, rid: str, index_date: date
                ) -> tuple[SourceRow | None, list[SourceRow]]:
    """(index scan, older non-failed scans best-ranked first)."""

    index_scan = adapter._selected_index_scan(rid, index_date)
    older_than = adapter._row_date(index_scan) if index_scan is not None else index_date
    scans = [
        row for row in adapter._eligible_rows("freesurfer", rid, index_date)
        if not adapter._scan_failed(row)
        and adapter._row_date(row) < older_than
        and adapter._morphometry_measures(adapter._map_freesurfer(row)[0])
    ]
    scans.sort(key=adapter._freesurfer_selection_key, reverse=True)
    return index_scan, scans


def attach_scans(adapter: ADNIDataAdapter, visits: list[Timepoint],
                 scans: list[SourceRow]) -> list[SourceRow]:
    """Attach scans to visits; returns the scans left over, best first."""

    remaining = list(scans)

    for scan in list(remaining):
        target = next(
            (visit for visit in visits
             if visit.scan is None and _same_code(visit.code, visit_code(scan.values))),
            None,
        )

        if target is not None:
            target.scan = scan
            remaining.remove(scan)

    for scan in list(remaining):
        scan_date = adapter._row_date(scan)
        candidates = [
            visit for visit in visits
            if visit.scan is None and abs((visit.date - scan_date).days) <= SCAN_MERGE_DAYS
        ]

        if candidates:
            target = min(candidates, key=lambda visit: (abs((visit.date - scan_date).days), visit.date))
            target.scan = scan
            remaining.remove(scan)

    return remaining


def merge_same_dates(timepoints: list[Timepoint]) -> tuple[list[Timepoint], int]:
    """One timepoint per date. Returns (timepoints, scans dropped)."""

    merged: dict[date, Timepoint] = {}
    dropped = 0

    # Diagnosis visits first, so their attached scan is the one kept.
    for point in sorted(timepoints, key=lambda p: p.kind != "diagnosis"):
        kept = merged.get(point.date)

        if kept is None:
            merged[point.date] = point
            continue

        if point.scan is not None:
            if kept.scan is None:
                kept.scan = point.scan
            else:
                dropped += 1

        kept.mmse = kept.mmse if kept.mmse is not None else point.mmse
        kept.cdr = kept.cdr if kept.cdr is not None else point.cdr

    return sorted(merged.values(), key=lambda p: p.date), dropped


def build_timeline(adapter: ADNIDataAdapter, rid: str, index_date: date,
                   index_viscode: str | None) -> Timeline:
    """A participant's prior timepoints, all dated before the index date."""

    visits = diagnosis_visits(adapter, rid, index_date, index_viscode)
    used = index_view_rows(adapter, rid, index_date, index_viscode)

    for visit in visits:
        visit.mmse = visit_score(adapter, "mmse", rid, visit, index_date, used)
        visit.cdr = visit_score(adapter, "cdr", rid, visit, index_date, used)

    index_scan, scans = prior_scans(adapter, rid, index_date)
    leftover = attach_scans(adapter, visits, scans)
    mri_only = [
        Timepoint(date=adapter._row_date(scan), kind="mri_only", code=visit_code(scan.values), scan=scan)
        for scan in leftover
    ]
    prior, dropped = merge_same_dates(visits + mri_only)

    for point in prior:
        if point.scan is not None:
            point.scan_date = adapter._row_date(point.scan)
            point.volumes = scan_volumes(adapter, point.scan)

    return Timeline(prior=prior, index_scan=index_scan, dropped_scans=dropped)


def index_timepoint(case: AgentCase, index_date: date, index_scan: SourceRow | None) -> Timepoint:
    """The index row from the case's agent-visible index view."""

    cognitive = case.tool_data.cognitive_assessments
    mri = case.tool_data.mri_features
    volumes = {name: number(mri.get(key)) for name, key in ADAPTER_VOLUMES.items()}
    volumes["Ventricles"] = ventricles(number(mri.get(LATERAL_VENTRICLES)), index_scan)
    volumes["WholeBrain"] = whole_brain(index_scan)
    return Timepoint(
        date=index_date, kind="index",
        mmse=number(cognitive.get("mmse")), cdr=number(cognitive.get("cdr_global")),
        scan=index_scan, scan_date=parse_adni_date(mri.get("morphometry_date")), volumes=volumes,
    )


def timeline_rows(timepoints: list[Timepoint], constants: dict[str, Any],
                  index_age: float | None, index_date: date) -> list[dict[str, Any]]:
    """Rows in the authors' format, oldest first; the first row is bl."""

    first = timepoints[0].date
    rows = []

    for position, point in enumerate(timepoints):
        month_bl = (point.date - first).days / DAYS_PER_MONTH
        age = (
            None if index_age is None
            else round(index_age + (point.date - index_date).days / DAYS_PER_YEAR, 6)
        )
        rows.append({
            "RID": None,
            "VISCODE": "bl" if position == 0 else f"m{max(1, round(month_bl))}",
            "Month_bl": round(month_bl, 6),
            "EXAMDATE": point.date.isoformat(),
            **constants,
            "MMSE": point.mmse,
            "DX": DX_CODES[point.dx] if point.dx in DX_CODES else None,
            "CDR": point.cdr,
            **{name: point.volumes.get(name) for name in VOLUME_INPUTS},
            "AGE": age,
            "curr_age": age,
            "SCANDATE": point.scan_date.isoformat() if point.scan_date else None,
        })

    return rows


def pseudo_participant(rows: list[dict[str, Any]], pseudo_id: int, call: str,
                       variant: str) -> list[dict[str, Any]]:
    """One pseudo-participant: prior DX missing, the index DX is the call."""

    if call not in DX_CODES or variant not in INPUT_VARIANTS:
        raise ValueError(f"Unknown call or variant: {call!r}, {variant!r}.")

    out = [dict(row, RID=pseudo_id) for row in rows]

    for row in out[:-1]:
        row["DX"] = None

    out[-1]["DX"] = DX_CODES[call]

    if variant == NO_MMSE_CDR:
        for row in out:
            row["MMSE"] = row["CDR"] = None

    return out


# --- checks for the report ----------------------------------------------------

def _close(first: Any, second: Any) -> bool:
    a, b = number(first), number(second)

    if a is None or b is None:
        return first is None and second is None

    return abs(a - b) < 1e-9


def index_mismatches(adapter: ADNIDataAdapter, case: AgentCase, rid: str, index_date: date,
                     index_viscode: str | None, index_scan: SourceRow | None) -> dict[str, bool]:
    """Whether the case's index view differs from the adapter's own reading."""

    cognitive = case.tool_data.cognitive_assessments
    mri = case.tool_data.mri_features
    mismatches = {}

    for table_key, (_, measure) in SCORE_COLUMNS.items():
        row, _ = adapter._select_index_cognitive(table_key, rid, index_date, index_viscode)
        expected = adapter._map_cognitive(row)[0].get(measure) if row is not None else None
        mismatches[measure] = not _close(expected, cognitive.get(measure))

    mapped = adapter._map_freesurfer(index_scan)[0] if index_scan is not None else {}

    for key in (*ADAPTER_VOLUMES.values(), LATERAL_VENTRICLES):
        mismatches[key] = not _close(mapped.get(key), mri.get(key))

    expected_date = adapter._row_date(index_scan).isoformat() if index_scan is not None else None
    mismatches["scan_date"] = expected_date != mri.get("morphometry_date")
    return mismatches


def freesurfer_checks(row: SourceRow) -> dict[str, bool | None]:
    """The three consistency checks on one scan; None when a value is missing."""

    def values(*columns: str) -> list[float] | None:
        found = [raw_volume(row, column) for column in columns]
        return None if any(value is None for value in found) else found

    results: dict[str, bool | None] = {}
    cortex = values("ST147SV", "ST148SV", "ST149SV")
    results[CORTEX_CHECK] = (
        None if cortex is None else abs(cortex[0] + cortex[1] - cortex[2]) <= CHECK_ABSOLUTE_TOLERANCE
    )
    white = values("ST150SV", "ST151SV", "ST152SV")
    results[WHITE_MATTER_CHECK] = (
        None if white is None else abs(white[0] + white[1] - white[2]) <= CHECK_ABSOLUTE_TOLERANCE
    )
    gray = values("ST154SV", "ST149SV", "ST153SV", "ST17SV", "ST76SV")
    results[TOTAL_GRAY_CHECK] = (
        None if gray is None or gray[0] == 0
        else abs(gray[0] - sum(gray[1:])) <= CHECK_RELATIVE_TOLERANCE * abs(gray[0])
    )
    return results


def qc_effects(row: SourceRow) -> dict[str, dict[str, bool]]:
    """Per regional QC flag: set (non-blank), failed, and blanked a model value."""

    effects = {}

    for flag, columns in QC_MODEL_COLUMNS.items():
        failed = qc_failed(row, flag)
        effects[flag] = {
            "non_blank": bool(row.values.get(flag, "").strip()),
            "failed": failed,
            "blanked_a_value": failed and any(raw_volume(row, column) is not None for column in columns),
        }

    return effects


@dataclass
class CaseRecord:
    case_id: str
    group: str
    prior_rows: int
    mri_only_rows: int
    dropped_scans: int
    rows_after_index: int
    index_scores_after_index: bool
    missing: dict[str, bool]
    mismatches: dict[str, bool]
    scans: list[SourceRow]


# --- building -----------------------------------------------------------------

@dataclass
class CohortEntry:
    rid: str
    case_id: str
    index_date: date
    viscode: str | None
    age: float | None
    group: str


def read_cohort(path: Path) -> list[CohortEntry]:
    entries = []

    for raw in read_csv_rows(path):
        row = normalized_cohort_row(raw)
        index = CohortIndex.from_row(row)

        if not index.rid or index.index_date is None:
            raise ValueError(f"{path.name}: a row has no RID or no parseable index date.")

        entries.append(CohortEntry(
            rid=index.rid, case_id=f"adni_{index.rid}", index_date=index.index_date,
            viscode=index.viscode, age=number(index.age), group=str(index.diagnosis or "unknown"),
        ))

    if len({entry.rid for entry in entries}) != len(entries):
        raise ValueError(f"{path.name} has duplicate RIDs.")

    return entries


def build_case_rows(adapter: ADNIDataAdapter, entry: CohortEntry, case: AgentCase
                    ) -> tuple[list[dict[str, Any]], CaseRecord]:
    """Rows for one case (index DX not yet set) and its report record."""

    stored_index = case.tool_data.demographics.get("index_visit_date")

    if stored_index is not None and stored_index != entry.index_date.isoformat():
        raise ValueError("A case file's index date differs from the cohort's; rebuild the cases.")

    timeline = build_timeline(adapter, entry.rid, entry.index_date, entry.viscode)
    index = index_timepoint(case, entry.index_date, timeline.index_scan)
    rows = timeline_rows([*timeline.prior, index], case_constants(case), entry.age, entry.index_date)
    last = entry.index_date.isoformat()
    offsets = case.tool_data.cognitive_assessments.get("index_row_offsets") or {}
    missing = {
        "education": rows[-1]["PTEDUCAT"] is None,
        "sex": rows[-1]["PTGENDER"] is None,
        "apoe": rows[-1]["APOE"] is None,
        "marital_status": rows[-1]["PTMARRY"] is None,
        "age": rows[-1]["AGE"] is None,
        "index_mmse": rows[-1]["MMSE"] is None,
        "index_cdr": rows[-1]["CDR"] is None,
        **{f"index_{name}": rows[-1][name] is None for name in VOLUME_INPUTS},
    }
    scans = [point.scan for point in (*timeline.prior, index) if point.scan is not None]
    record = CaseRecord(
        case_id=entry.case_id,
        group=entry.group,
        prior_rows=len(timeline.prior),
        mri_only_rows=sum(point.kind == "mri_only" for point in timeline.prior),
        dropped_scans=timeline.dropped_scans,
        rows_after_index=sum(
            row["EXAMDATE"] > last or (row["SCANDATE"] or "") > last for row in rows
        ),
        index_scores_after_index=any(
            isinstance(offsets.get(table), (int, float)) and offsets[table] < 0 for table in SCORE_COLUMNS
        ),
        missing=missing,
        mismatches=index_mismatches(adapter, case, entry.rid, entry.index_date, entry.viscode, timeline.index_scan),
        scans=scans,
    )
    return rows, record


def build_all(adapter: ADNIDataAdapter, entries: list[CohortEntry], cases_dir: Path
              ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[CaseRecord]]:
    """(input rows, map rows, records) for every case, call and variant."""

    missing_cases = [entry for entry in entries if not (cases_dir / f"{entry.case_id}.json").is_file()]

    if missing_cases:
        raise FileNotFoundError(f"{len(missing_cases)} cohort participant(s) have no case file in --cases-dir.")

    table: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []
    records: list[CaseRecord] = []
    pseudo_id = 0

    for entry in entries:
        case = load_case(cases_dir / f"{entry.case_id}.json")
        rows, record = build_case_rows(adapter, entry, case)
        records.append(record)

        for variant in INPUT_VARIANTS:
            for call in CALLS:
                pseudo_id += 1
                table.extend(pseudo_participant(rows, pseudo_id, call, variant))
                mapping.append({"pseudo_id": pseudo_id, "case_id": entry.case_id,
                                "call": call, "variant": variant, "history": CURRENT_ONLY})

    return table, mapping, records


# --- report -------------------------------------------------------------------

def _spread(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"median": None, "min": None, "max": None}

    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def _summary(records: list[CaseRecord]) -> dict[str, Any]:
    return {
        "cases_built": len(records),
        "prior_rows_per_case": _spread([r.prior_rows for r in records]),
        "mri_only_rows": sum(r.mri_only_rows for r in records),
        "cases_with_mri_only_rows": sum(r.mri_only_rows > 0 for r in records),
        "scans_dropped_on_a_shared_date": sum(r.dropped_scans for r in records),
        "rows_dated_after_index": sum(r.rows_after_index for r in records),
        "cases_with_index_score_measured_after_index": sum(r.index_scores_after_index for r in records),
        "missing": {key: sum(r.missing[key] for r in records) for key in (records[0].missing if records else {})},
        "index_view_mismatches": {
            key: sum(r.mismatches[key] for r in records) for key in (records[0].mismatches if records else {})
        },
    }


def _scan_summary(records: list[CaseRecord]) -> dict[str, Any]:
    scans = [scan for record in records for scan in record.scans]
    checks = [freesurfer_checks(scan) for scan in scans]
    effects = [qc_effects(scan) for scan in scans]
    return {
        "scans_used": len(scans),
        "consistency": {
            name: {
                "computable": sum(check[name] is not None for check in checks),
                "consistent": sum(check[name] is True for check in checks),
            }
            for name in FREESURFER_CHECKS
        },
        "regional_qc": {
            flag: {kind: sum(effect[flag][kind] for effect in effects)
                   for kind in ("non_blank", "failed", "blanked_a_value")}
            for flag in QC_MODEL_COLUMNS
        },
    }


def consistency_problems(scan_summary: dict[str, Any]) -> list[str]:
    """The checks that do not hold for (nearly) all computable scans."""

    problems = []

    for name, counts in scan_summary["consistency"].items():
        if counts["computable"] == 0:
            problems.append(f"{name}: no scan has all the values")
        elif counts["consistent"] < NEARLY_ALL * counts["computable"]:
            problems.append(f"{name}: {counts['consistent']} of {counts['computable']} scans")

    return problems


def build_report(records: list[CaseRecord],
                 table: list[dict[str, Any]], mapping: list[dict[str, Any]],
                 lookback_months: int) -> dict[str, Any]:
    sets = {ALL_COHORT: records}

    report: dict[str, Any] = {
        "settings": {
            "lookback_months": lookback_months,
            "scan_merge_days": SCAN_MERGE_DAYS,
            "calls": list(CALLS),
            "input_variants": list(INPUT_VARIANTS),
            "dx_history": CURRENT_ONLY,
            "whole_brain_columns": len(WHOLE_BRAIN_COLUMNS),
            "ventricles": "lateral + inferior lateral, both sides; blank when VENTQC fails",
        },
        "pseudo_participants": len(mapping),
        "input_rows": len(table),
        "cohorts": {},
    }

    for name, subset in sets.items():
        groups = sorted({record.group for record in subset})
        scans = _scan_summary(subset)
        report["cohorts"][name] = {
            "total": _summary(subset),
            "by_group": {group: _summary([r for r in subset if r.group == group]) for group in groups},
            "freesurfer_scans": scans,
            "stop_before_precompute": consistency_problems(scans),
        }

    return report


def report_markdown(report: dict[str, Any]) -> str:
    lines = ["# L2C-FNN input build (counts only)", ""]
    lines.append(f"Pseudo-participants: {report['pseudo_participants']}; input rows: {report['input_rows']}.")
    lines.append("")

    for name, section in report["cohorts"].items():
        lines += [f"## {name}", ""]
        groups = ["total", *section["by_group"]]
        summaries = {"total": section["total"], **section["by_group"]}
        lines.append("| | " + " | ".join(groups) + " |")
        lines.append("|---|" + "---|" * len(groups))

        def add(label: str, getter) -> None:
            lines.append(f"| {label} | " + " | ".join(str(getter(summaries[g])) for g in groups) + " |")

        add("cases built", lambda s: s["cases_built"])
        add("prior rows per case: median (min-max)", lambda s: (
            f"{s['prior_rows_per_case']['median']} ({s['prior_rows_per_case']['min']}-{s['prior_rows_per_case']['max']})"
        ))
        add("MRI-only rows", lambda s: s["mri_only_rows"])
        add("scans dropped on a shared date", lambda s: s["scans_dropped_on_a_shared_date"])
        add("rows dated after the index (must be 0)", lambda s: s["rows_dated_after_index"])
        add("index score measured after the index (within 30 days)",
            lambda s: s["cases_with_index_score_measured_after_index"])

        for key in section["total"]["missing"]:
            add(f"missing: {key}", lambda s, key=key: s["missing"][key])

        for key in section["total"]["index_view_mismatches"]:
            add(f"mismatch (expected 0): {key}", lambda s, key=key: s["index_view_mismatches"][key])

        scans = section["freesurfer_scans"]
        lines += ["", f"Scans used: {scans['scans_used']}.", ""]
        lines += ["| check | computable | consistent |", "|---|---|---|"]

        for check, counts in scans["consistency"].items():
            lines.append(f"| {check} | {counts['computable']} | {counts['consistent']} |")

        lines += ["", "| QC flag | non-blank | failed | blanked a model value |", "|---|---|---|---|"]

        for flag, counts in scans["regional_qc"].items():
            lines.append(f"| {flag} | {counts['non_blank']} | {counts['failed']} | {counts['blanked_a_value']} |")

        lines.append("")

        if section["stop_before_precompute"]:
            lines.append("**Stop before the precompute:** " + "; ".join(section["stop_before_precompute"]) + ".")
            lines.append("")

    return "\n".join(lines)


# --- files and command line ---------------------------------------------------

def check_outside_repository(path: Path, label: str) -> None:
    """Row-level files must not be written inside a git repository."""

    resolved = Path(path).expanduser().resolve()

    for folder in (resolved.parent, *resolved.parent.parents):
        if (folder / ".git").exists():
            raise ValueError(f"{label} must be outside any git repository: it holds row-level data.")


def _cell(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, float):
        return repr(value)

    return str(value)


def write_rows(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows([[_cell(row.get(column)) for column in columns] for row in rows])


def run(data_dir: Path, cohort_path: Path, cases_dir: Path, input_table: Path, map_path: Path,
        report_dir: Path,
        lookback_months: int = DEFAULT_LOOKBACK_MONTHS) -> dict[str, Any]:
    check_outside_repository(input_table, "--input-table")
    check_outside_repository(map_path, "--map")
    entries = read_cohort(cohort_path)

    adapter = ADNIDataAdapter(
        data_dir, participant_ids={normalize_rid(entry.rid) for entry in entries},
        lookback_months=lookback_months,
    )
    table, mapping, records = build_all(adapter, entries, Path(cases_dir))
    report = build_report(records, table, mapping, lookback_months)
    write_rows(input_table, INPUT_COLUMNS, table)
    write_rows(map_path, MAP_COLUMNS, mapping)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / REPORT_JSON).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (report_dir / REPORT_MD).write_text(report_markdown(report) + "\n", encoding="utf-8")
    return report


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="ADNI tables (searched recursively)")
    parser.add_argument("--cohort", type=Path, required=True, help="cohort.csv: every case to precompute")
    parser.add_argument("--cases-dir", type=Path, required=True, help="built case files (adni_<RID>.json)")
    parser.add_argument("--input-table", type=Path, required=True, help="output CSV, outside any git repository")
    parser.add_argument("--map", type=Path, required=True, help="pseudo-participant map, outside any git repository")
    parser.add_argument("--report-dir", type=Path, required=True, help="counts-only report folder")
    parser.add_argument("--lookback-months", type=int, default=DEFAULT_LOOKBACK_MONTHS,
                        help="as used to build the cases (default: %(default)s)")
    return parser


def main(arguments: list[str] | None = None) -> int:
    parser = build_argument_parser()
    parsed = parser.parse_args(arguments)

    try:
        report = run(parsed.data_dir, parsed.cohort, parsed.cases_dir, parsed.input_table, parsed.map,
                     parsed.report_dir, lookback_months=parsed.lookback_months)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(report_markdown(report))
    print(f"Report: {parsed.report_dir / REPORT_MD}")
    stop = any(section["stop_before_precompute"] for section in report["cohorts"].values())

    if stop:
        print("STOP: a FreeSurfer consistency check does not hold for nearly all scans; "
              "report this before running run_l2c.py.")
        return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
