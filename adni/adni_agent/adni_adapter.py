"""Convert ADNI CSV exports into framework case and gold schemas."""

from __future__ import annotations

import calendar
import csv
import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from adni_agent.prior_visits import BIOMARKER_SERIES, has_prior_visit_values
from adni_agent.schemas import (
    AgentCase,
    GoldEvaluationData,
    GoldProgression,
    PatientVisibleData,
    ToolAccessibleData,
)
import json
from functools import lru_cache


MISSING_VALUES = {
    "",
    "-4",
    "-4.0",
    "<NA>",
    "NA",
    "N/A",
    "NAN",
    "NONE",
    "NULL",
}

# The agent sees this for any index visit, so it says nothing about which one.
INDEX_VISIT_LABEL = "current_visit"

DEFAULT_LOOKBACK_MONTHS = 12
SAME_VISIT_WINDOW_DAYS = 30
SCREENING_WINDOW_DAYS = 90
DAYS_PER_MONTH = 30.4375

# Score columns where -1 means "not done". This is per column because -1 is a
# valid value for some PET fields and Centiloid.
MINUS_ONE_MISSING_COLUMNS = frozenset(
    {
        "MMSCORE",
        "CDGLOBAL",
        "CDRSB",
        "FAQTOTAL",
        "TOTSCORE",
        "TOTAL13",
        "AVTOT1",
        "AVTOT2",
        "AVTOT3",
        "AVTOT4",
        "AVTOT5",
        "AVTOTB",
        "AVDEL30MIN",
        "AVDELTOT",
        "LIMMTOTAL",
        "LDELTOTAL",
        "TRAASCOR",
        "TRABSCOR",
        "CATANIMSC",
        "BNTTOTAL",
        "CLOCKSCOR",
        "COPYSCOR",
        "MOCA",
    }
)
SCORE_MISSING_CODES: dict[str, frozenset[int]] = {
    "TRAASCOR": frozenset({0, 996}),
    "TRABSCOR": frozenset({0, 996}),
}
SCORE_MAXIMUM_VALID: dict[str, int] = {
    "TRAASCOR": 150,
    "TRABSCOR": 300,
    "AVTOT1": 15,
    "AVTOT2": 15,
    "AVTOT3": 15,
    "AVTOT4": 15,
    "AVTOT5": 15,
}

RAVLT_TRIAL_COLUMNS = ("AVTOT1", "AVTOT2", "AVTOT3", "AVTOT4", "AVTOT5")

# INITHEALTH records naming a diagnosis or cognitive state are dropped whole.
# Abbreviations are upper case only, so words like "ad hoc" are not matched.
INITHEALTH_DIAGNOSIS_PATTERN = re.compile(
    r"\b(?:"
    r"(?i:mild\s+cognitive\s+impairment)"
    r"|(?i:cognitively\s+normal)"
    r"|(?i:subjective\s+(?:cognitive|memory)\s+"
    r"(?:decline|complaints?|concerns?|impairment))"
    r"|(?i:dement\w*)"
    r"|(?i:alzheimer\w*)"
    r"|(?i:(?:probable|possible)\s+ad)"
    r"|(?i:a?mci|emci|lmci)"
    r"|AD|SCD|SMC"
    r")\b"
)

# Generic and brand names, because CMMED is free text. Used for reporting only.
COGNITIVE_DRUG_PATTERN = re.compile(
    r"donepezil|aricept"
    r"|rivastigmine|exelon"
    r"|galantamine|galanthamine|razadyne|reminyl"
    r"|memantine|namenda|namzaric"
    r"|aducanumab|aduhelm"
    r"|lecanemab|leqembi",
    re.IGNORECASE,
)

MRI_OUTLIER_HIPPOCAMPUS = ("ST29SV", "ST88SV")
MRI_OUTLIER_COLUMNS = (
    "ST10CV",
    *MRI_OUTLIER_HIPPOCAMPUS,
    "ST24CV",
    "ST83CV",
)
MRI_OUTLIER_Z_LIMIT = 4

# ADNI's missing code however many decimals the export writes, e.g. -4.00.
MISSING_NUMBER_PATTERN = re.compile(r"-4(?:\.0*)?")

TABLE_PREFIXES: dict[str, tuple[str, ...]] = {
    "registry": ("REGISTRY_", "REGISTRY"),
    "ptdemog": ("PTDEMOG_", "PTDEMOG"),
    "mmse": ("MMSE_", "MMSE"),
    "moca": ("MOCA_", "MOCA"),
    "cdr": ("CDR_", "CDR"),
    "adas": ("ADAS_", "ADAS"),
    "faq": ("FAQ_", "FAQ"),
    "neurobat": ("NEUROBAT_", "NEUROBAT"),
    "ecog": ("ECOGPT_", "ECOGPT"),
    "inithealth": ("INITHEALTH_", "INITHEALTH"),
    "recmhist": ("RECMHIST_", "RECMHIST"),
    # Not used for cases: health problems come from RECMHIST and INITHEALTH.
    "medhist": ("MEDHIST_", "MEDHIST"),
    "medications": ("RECCMEDS_", "RECCMEDS", "RECMEDS_"),
    "fhq": ("FHQ_", "FHQ"),
    "famhxpar": ("FAMHXPAR_", "FAMHXPAR"),
    "famhxsib": ("FAMHXSIB_", "FAMHXSIB"),
    "mrimeta": ("MRIMETA_", "MRIMETA"),
    "mri3meta": ("MRI3META_", "MRI3META"),
    "freesurfer": ("UCSFFSX7_", "UCSFFSX7"),
    "csf": (
        "UPENNBIOMK_ROCHE_ELECSYS_",
        "UPENNBIOMK_ROCHE_ELECSYS",
        "UPENNBIOMK12_2020",
        "UPENNBIOMK10",
    ),
    "amyloid_pet": ("UCBERKELEY_AMY_6MM_", "UCBERKELEY_AMY_6MM"),
    "tau_pet": ("UCBERKELEY_TAU_6MM_", "UCBERKELEY_TAU_6MM"),
    "apoe": ("APOERES_", "APOERES"),
    "dxsum": ("DXSUM_", "DXSUM"),
}

DATE_COLUMNS: dict[str, tuple[str, ...]] = {
    "registry": ("EXAMDATE",),
    "ptdemog": ("VISDATE",),
    "mmse": ("VISDATE",),
    "moca": ("VISDATE",),
    "cdr": ("VISDATE",),
    "adas": ("VISDATE",),
    "faq": ("VISDATE",),
    "neurobat": ("VISDATE",),
    "ecog": ("VISDATE",),
    "inithealth": ("VISDATE",),
    "recmhist": ("VISDATE",),
    "medications": ("VISDATE",),
    "fhq": ("VISDATE",),
    "famhxpar": ("VISDATE",),
    "famhxsib": ("VISDATE",),
    "mrimeta": ("EXAMDATE",),
    "mri3meta": ("EXAMDATE",),
    "freesurfer": ("EXAMDATE",),
    "csf": ("DRAWDATE", "EXAMDATE"),
    "amyloid_pet": ("SCANDATE",),
    "tau_pet": ("SCANDATE",),
    "apoe": ("APTESTDT",),
    "dxsum": ("EXAMDATE",),
}

COGNITIVE_FIELDS: dict[str, dict[str, str]] = {
    "mmse": {"mmse": "MMSCORE"},
    "moca": {"moca": "MOCA"},
    "cdr": {
        "cdr_global": "CDGLOBAL",
        "cdr_sum_of_boxes": "CDRSB",
    },
    "adas": {
        "adas_total": "TOTSCORE",
        "adas_total_13": "TOTAL13",
    },
    "faq": {"faq_total": "FAQTOTAL"},
    "neurobat": {
        "logical_memory_immediate": "LIMMTOTAL",
        "logical_memory_delayed": "LDELTOTAL",
        "ravlt_delayed_recall": "AVDEL30MIN",
        "ravlt_list_b": "AVTOTB",
        "ravlt_recognition": "AVDELTOT",
        "trail_making_a_seconds": "TRAASCOR",
        "trail_making_b_seconds": "TRABSCOR",
        "category_fluency_animals": "CATANIMSC",
        "boston_naming_total": "BNTTOTAL",
        "clock_score": "CLOCKSCOR",
        "copy_score": "COPYSCOR",
    },
}

# ECog-Pt goes only to the patient agent, as plain-language lines; no tool
# returns it. Item columns in form order (domain, then question number). The
# wording comes from the data dictionary for the row's own phase, because
# VISSPAT5-8 mean different items in ADNIGO/ADNI2 and in ADNI3.
ECOG_TABLE = "ECOGPT"
ECOG_PHASES = ("ADNIGO", "ADNI2", "ADNI3")
ECOG_ITEM_COLUMNS = (
    *(f"MEMORY{number}" for number in range(1, 9)),
    *(f"LANG{number}" for number in range(1, 10)),
    *(f"VISSPAT{number}" for number in range(1, 9)),
    *(f"PLAN{number}" for number in range(1, 6)),
    *(f"ORGAN{number}" for number in range(1, 7)),
    *(f"DIVATT{number}" for number in range(1, 5)),
)
# The dictionary keeps a removed ADNIGO/ADNI2 field under this prefix.
ECOG_REMOVED_FIELD_PREFIX = "duplicate field removed"
ECOG_RATING_PHRASES = {
    "1": "better or no change",
    "2": "questionable or occasionally worse",
    "3": "consistently a little worse",
    "4": "consistently much worse",
    "9": "not sure",
}
ECOG_CONCERN_COLUMN = "CONCERN"
ECOG_CONCERN_TEXT = "Concerned that you have a memory or other thinking problem"
ECOG_CONCERN_ANSWERS = {"1": "yes", "0": "no"}
# "included", or why a case's list is empty. Counted in the build report.
ECOG_STATUSES = (
    "included",
    "no_index_row",
    "all_items_missing",
    "unknown_phase",
    "no_dictionary_wording",
)

# Health problems come from RECMHIST (ADNI1/GO/2) and INITHEALTH (ADNI3/4). Only
# these three facts are shown; body system, source table and the other fields
# are never stored in a case.
HEALTH_PROBLEM_SOURCES = {
    "recmhist": {
        "table": "RECMHIST",
        "description": "MHDESC",
        "onset": "MHDTONSET",
        "current": "MHCUR",
        "category": "MHNUM",
    },
    "inithealth": {
        "table": "INITHEALTH",
        "description": "IHDESC",
        "onset": "IHDTONSET",
        "current": "IHONGOING",
        "category": "IHSYMPTOM",
    },
}

# One label set for both tables' body-system codes, checked against the
# dictionary. Original labels and codes are never output. INITHEALTH 19
# (cognitive problems) becomes "Neurologic", so no label points toward a
# diagnosis.
_SHARED_BODY_SYSTEMS = {
    "1": "Psychiatric",
    "2": "Neurologic",
    "3": "HEENT",
    "4": "Cardiovascular",
    "5": "Respiratory",
    "6": "Hepatic",
    "7": "Dermatologic",
    "8": "Musculoskeletal",
    "9": "Endocrine",
    "10": "Gastrointestinal",
    "11": "Hematologic",
    "12": "Renal/genitourinary",
    "13": "Allergies",
    "17": "Malignancy",
}
SUBSTANCE_USE = "Smoking, alcohol or drug use"
SURGERY = "Surgery"
OTHER_BODY_SYSTEM = "Other"
BODY_SYSTEM_LABELS = {
    "recmhist": {
        **_SHARED_BODY_SYSTEMS,
        "14": SUBSTANCE_USE,
        "15": SUBSTANCE_USE,
        "16": SUBSTANCE_USE,
        "18": SURGERY,
        "19": OTHER_BODY_SYSTEM,
    },
    "inithealth": {
        **_SHARED_BODY_SYSTEMS,
        "14": SUBSTANCE_USE,
        "18": OTHER_BODY_SYSTEM,
        "19": "Neurologic",
    },
}

HEALTH_PROBLEM_DROP_REASONS = (
    "no_visdate",
    "after_index",
    "no_description",
    "masked",
    "onset_after_index",
    "duplicate",
)

MARITAL_STATUS_CODES = {
    "1": "Married",
    "2": "Widowed",
    "3": "Divorced",
    "4": "Never married",
    "5": "Unknown",
    "6": "Domestic partnership",
}

FAMILY_HISTORY_COLUMNS = (
    "FHQSOURCE",
    "FHQMOM",
    "FHQMOMAD",
    "FHQDAD",
    "FHQDADAD",
    "FHQSIB",
)

FREESURFER_FIELDS: dict[str, tuple[str, str]] = {
    "left_hippocampal_volume_mm3": ("ST29SV", "HIPPOQC"),
    "right_hippocampal_volume_mm3": ("ST88SV", "HIPPOQC"),
    "left_lateral_ventricular_volume_mm3": ("ST37SV", "VENTQC"),
    "right_lateral_ventricular_volume_mm3": ("ST96SV", "VENTQC"),
    "left_entorhinal_volume_mm3": ("ST24CV", "HIPPOQC"),
    "right_entorhinal_volume_mm3": ("ST83CV", "HIPPOQC"),
    "left_fusiform_volume_mm3": ("ST26CV", "HIPPOQC"),
    "right_fusiform_volume_mm3": ("ST85CV", "HIPPOQC"),
    "left_middle_temporal_volume_mm3": ("ST40CV", "TEMPQC"),
    "right_middle_temporal_volume_mm3": ("ST99CV", "TEMPQC"),
    "total_gray_matter_volume_mm3": ("ST154SV", "OVERALLQC"),
    "supratentorial_volume_mm3": ("ST155SV", "OVERALLQC"),
    "intracranial_volume_mm3": ("ST10CV", "OVERALLQC"),
}

# The dictionary lists the fusiform under both TEMPQC and HIPPOQC, so a failure
# of either excludes it. Entorhinal is listed under HIPPOQC only.
FREESURFER_ADDITIONAL_QC: dict[str, tuple[str, ...]] = {
    "left_fusiform_volume_mm3": ("TEMPQC",),
    "right_fusiform_volume_mm3": ("TEMPQC",),
}

FREESURFER_DERIVED_FIELDS: dict[
    str,
    tuple[str, str],
] = {
    "hippocampal_volume_mm3": (
        "left_hippocampal_volume_mm3",
        "right_hippocampal_volume_mm3",
    ),
    "ventricular_volume_mm3": (
        "left_lateral_ventricular_volume_mm3",
        "right_lateral_ventricular_volume_mm3",
    ),
    "entorhinal_volume_mm3": (
        "left_entorhinal_volume_mm3",
        "right_entorhinal_volume_mm3",
    ),
    "fusiform_volume_mm3": (
        "left_fusiform_volume_mm3",
        "right_fusiform_volume_mm3",
    ),
    "middle_temporal_volume_mm3": (
        "left_middle_temporal_volume_mm3",
        "right_middle_temporal_volume_mm3",
    ),
}

MRI_ACQUISITION_FIELDS = {
    "field_strength": "FIELD_STRENGTH",
    "field_strength_t": "FLDSTRNGTH",
}

AMYLOID_PET_FIELDS = {
    "tracer": "TRACER",
    "centiloid": "CENTILOIDS",
    "summary_suvr": "SUMMARY_SUVR",
}

TAU_PET_FIELDS = {
    "tracer": "TRACER",
    "meta_temporal_suvr": "META_TEMPORAL_SUVR",
}

# Mapped biomarker fields that describe a measurement rather than being one.
BIOMARKER_CONTEXT_FIELDS = frozenset({"tracer", "batch"})

APOE_ALLELES = frozenset({"2", "3", "4"})

DICTIONARY_TABLE_BY_KEY = {
    "inithealth": "INITHEALTH",
    "recmhist": "RECMHIST",
    "fhq": "FHQ",
    "famhxpar": "FAMHXPAR",
    "famhxsib": "FAMHXSIB",
    "medications": "RECCMEDS",
    "csf": "UPENNBIOMK_ROCHE_ELECSYS",
    "amyloid_pet": "UCBERKELEY_AMY_6MM",
    "tau_pet": "UCBERKELEY_TAU_6MM",
    "freesurfer": "UCSFFSX7",
}

DICTIONARY_FIELDS: dict[str, set[str]] = {
    ECOG_TABLE: set(ECOG_ITEM_COLUMNS),
    "INITHEALTH": {"IHONGOING"},
    "RECMHIST": {"MHCUR"},
    "FHQ": set(FAMILY_HISTORY_COLUMNS),
    "FAMHXPAR": {"MOTHDEM", "MOTHAD", "FATHDEM", "FATHAD"},
    "FAMHXSIB": {"SIBRELAT", "SIBDEMENT", "SIBAD"},
    "RECCMEDS": {"CMCONT"},
    "UPENNBIOMK_ROCHE_ELECSYS": {
        "ABETA40",
        "ABETA42",
        "AB40",
        "ABETA",
        "AB4240",
        "TAU",
        "PTAU",
        "BATCH",
    },
    "UPENNBIOMK10": {
        "ABETA40",
        "ABETA42",
        "TAU",
        "PTAU",
    },
    "UPENNBIOMK12_2020": {
        "AB40",
        "ABETA",
        "AB4240",
        "TAU",
        "PTAU",
    },
    "UCBERKELEY_AMY_6MM": {
        "TRACER",
        "CENTILOIDS",
        "SUMMARY_SUVR",
        "AMYLOID_STATUS",
        "QC_FLAG",
    },
    "UCBERKELEY_TAU_6MM": {
        "TRACER",
        "META_TEMPORAL_SUVR",
        "QC_FLAG",
    },
    "UCSFFSX7": {
        "IMAGEUID",
        "STATUS",
        "FSVER",
        "OVERALLQC",
        "TEMPQC",
        "VENTQC",
        "HIPPOQC",
        *{
            source_column
            for source_column, _ in FREESURFER_FIELDS.values()
        },
    },
}


@dataclass(frozen=True)
class SourceRow:
    """One source row with stable ordering metadata."""

    table_key: str
    source_table: str
    row_number: int
    values: dict[str, str]


@dataclass(frozen=True)
class MedicationDate:
    """A medication date represented as its possible calendar range."""

    earliest: date
    latest: date
    display: str


@dataclass(frozen=True)
class DictionaryDefinition:
    """One filtered ADNI data-dictionary definition."""

    phase: str
    table: str
    field: str
    text: str
    code: str
    units: str
    status: str
    mapping_notes: str

    @property
    def code_values(self) -> dict[str, str]:
        """Parse explicit semicolon-delimited code definitions."""

        values: dict[str, str] = {}

        for item in f"{self.code};{self.text}".split(";"):
            if "=" not in item:
                continue

            raw_code, meaning = item.split("=", 1)
            raw_code_match = re.search(
                r"(-?\d+(?:\.\d+)?)\s*$",
                raw_code,
            )

            if raw_code_match is None:
                continue

            raw_code = raw_code_match.group(1)
            meaning = meaning.strip()

            if raw_code and meaning:
                values[raw_code] = meaning

        return values


class FilteredDataDictionary:
    """Load only dictionary entries used by the adapter."""

    def __init__(
        self,
        path: Path | None,
        requested_fields: dict[str, set[str]],
    ) -> None:
        self.path = path
        self.definitions: dict[
            tuple[str, str],
            list[DictionaryDefinition],
        ] = defaultdict(list)

        if path is None:
            return

        with path.open(
            encoding="utf-8-sig",
            newline="",
        ) as input_file:
            for raw_row in csv.DictReader(input_file):
                table = str(raw_row.get("TBLNAME") or "").strip().upper()
                field = str(raw_row.get("FLDNAME") or "").strip().upper()

                if field not in requested_fields.get(table, set()):
                    continue

                self.definitions[(table, field)].append(
                    DictionaryDefinition(
                        phase=str(raw_row.get("PHASE") or "").strip(),
                        table=table,
                        field=field,
                        text=str(raw_row.get("TEXT") or "").strip(),
                        code=str(raw_row.get("CODE") or "").strip(),
                        units=str(raw_row.get("UNITS") or "").strip(),
                        status=str(raw_row.get("STATUS") or "").strip(),
                        mapping_notes=str(
                            raw_row.get("MAPPING_NOTES") or ""
                        ).strip(),
                    )
                )

    def definition(
        self,
        table: str,
        field: str,
        phase: str | None = None,
    ) -> DictionaryDefinition | None:
        """Select the most applicable, complete definition."""

        candidates = self.definitions.get(
            (table.upper(), field.upper()),
            [],
        )

        if not candidates:
            return None

        normalized_phase = str(phase or "").strip().upper()
        return max(
            candidates,
            key=lambda definition: (
                bool(
                    normalized_phase
                    and definition.phase.upper() == normalized_phase
                ),
                bool(definition.code),
                bool(definition.units),
                len(definition.code),
                len(definition.text),
                definition.phase,
            ),
        )

    def phase_definition(
        self,
        table: str,
        field: str,
        phase: str,
    ) -> DictionaryDefinition | None:
        """Return the definition for exactly this phase, never another's."""

        normalized_phase = normalize_phase(phase)

        for definition in self.definitions.get(
            (table.upper(), field.upper()),
            [],
        ):
            if normalize_phase(definition.phase) == normalized_phase:
                return definition

        return None

    def decode(
        self,
        table: str,
        field: str,
        raw_value: Any,
        phase: str | None = None,
    ) -> str | None:
        """Decode a value only when the dictionary explicitly defines it."""

        definition = self.definition(table, field, phase)

        if definition is None:
            return None

        raw_text = str(raw_value or "").strip()
        candidates = [raw_text]

        if raw_text.endswith(".0"):
            candidates.append(raw_text[:-2])

        for candidate in candidates:
            if candidate in definition.code_values:
                return definition.code_values[candidate]

        return None

    def metadata(
        self,
        table: str,
        field: str,
        phase: str | None = None,
    ) -> dict[str, str]:
        """Return nonempty dictionary metadata for a mapped field."""

        definition = self.definition(table, field, phase)

        if definition is None:
            return {}

        metadata = {
            "description": definition.text,
            "units": definition.units,
            "status": definition.status,
            "mapping_notes": definition.mapping_notes,
        }
        return {
            key: value
            for key, value in metadata.items()
            if value
        }


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV using normalized, case-insensitive headers."""

    csv_path = Path(path)

    with csv_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as input_file:
        reader = csv.DictReader(input_file)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        normalized_headers = [
            str(field).strip().upper()
            for field in reader.fieldnames
        ]
        rows: list[dict[str, str]] = []

        for raw_row in reader:
            row = {
                header: str(raw_row.get(original) or "").strip()
                for original, header in zip(
                    reader.fieldnames,
                    normalized_headers,
                )
            }
            rows.append(row)

    return rows


def normalize_rid(value: Any) -> str:
    """Normalize RID text without changing its deidentified value."""

    normalized = str(value or "").strip()
    return re.sub(r"\.0$", "", normalized)


def integer_code_text(value: Any) -> str:
    """Return a code or year cell without a trailing CSV artifact ``.0``."""

    return re.sub(r"\.0$", "", str(value or "").strip())


def normalize_phase(value: Any) -> str | None:
    """Normalize an ADNI phase name, e.g. "ADNI GO" to "ADNIGO"."""

    text = re.sub(r"[\s_-]", "", str(value or "")).upper()
    return text or None


def clean_ecog_wording(text: str) -> str:
    """Drop the question number and trailing full stop; keep the rest."""

    without_number = re.sub(r"^\s*\d+\s*\.\s*", "", text)
    return without_number.strip().rstrip(".").strip()


def ecog_rating(value: Any) -> str | None:
    """Decode one ECog-Pt item code; missing or unlisted codes give None."""

    return ECOG_RATING_PHRASES.get(integer_code_text(value))


def parse_adni_date(value: Any) -> date | None:
    """Parse the date formats ADNI exports use."""

    text = str(value or "").strip()

    if is_missing(text):
        return None

    for date_format in (
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m/%d/%y",
        "%d-%b-%Y",
        "%Y/%m/%d",
    ):
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue

    return None


def parse_medication_date(value: Any) -> MedicationDate | None:
    """Parse exact or explicitly partial medication dates.

    Partial month/year and year values are retained as ranges so status is
    assigned only when the entire possible range is on one side of the index
    date. This avoids turning an imprecise source value into a fabricated day.
    """

    text = str(value or "").strip()

    if is_missing(text):
        return None

    exact = parse_adni_date(text)

    if exact is not None:
        return MedicationDate(exact, exact, exact.isoformat())

    for date_format in ("%m/%Y", "%m-%Y"):
        try:
            parsed = datetime.strptime(text, date_format).date()
        except ValueError:
            continue

        last_day = calendar.monthrange(parsed.year, parsed.month)[1]
        return MedicationDate(
            earliest=date(parsed.year, parsed.month, 1),
            latest=date(parsed.year, parsed.month, last_day),
            display=text,
        )

    if re.fullmatch(r"\d{4}", text):
        year = int(text)

        try:
            return MedicationDate(
                earliest=date(year, 1, 1),
                latest=date(year, 12, 31),
                display=text,
            )
        except ValueError:
            return None

    return None


def normalize_description(text: str) -> str:
    """Matching key for a description: lowercase, single spaces, no trailing
    full stop, comma or semicolon. Exact matching only, never fuzzy."""

    collapsed = re.sub(r"\s+", " ", text.lower())
    return re.sub(r"[\s.,;]+$", "", collapsed).strip()


def parse_onset_date(value: Any) -> MedicationDate | None:
    """Parse a full or partial onset date, including year-month (2005-06)."""

    parsed = parse_medication_date(value)

    if parsed is not None:
        return parsed

    try:
        start = datetime.strptime(str(value or "").strip(), "%Y-%m").date()
    except ValueError:
        return None

    last_day = calendar.monthrange(start.year, start.month)[1]
    return MedicationDate(
        earliest=start,
        latest=date(start.year, start.month, last_day),
        display=str(value).strip(),
    )


def normalize_binary_meaning(
    raw_value: Any,
    decoded_value: str | None,
) -> str:
    """Normalize only explicit yes/no/unknown meanings.

    Numeric values require a data-dictionary decoding. Text values may state
    their meaning directly. Unrecognized values remain unknown.
    """

    raw = typed_value(raw_value)

    if raw is None:
        return "unknown"

    candidate: str | None = decoded_value

    if candidate is None and isinstance(raw, str):
        candidate = raw

    if candidate is None:
        return "unknown"

    normalized = re.sub(
        r"[\s_-]+",
        " ",
        candidate.strip().casefold(),
    )

    if normalized in {
        "yes",
        "y",
        "true",
        "present",
        "reported",
    } or normalized.startswith("yes "):
        return "yes"

    if normalized in {
        "no",
        "n",
        "false",
        "absent",
        "not reported",
    } or normalized.startswith("no "):
        return "no"

    return "unknown"


def medication_status_at_index(
    *,
    index_date: date,
    start: MedicationDate | None,
    end: MedicationDate | None,
    continuing: str,
    source_date: date | None,
) -> tuple[str, str]:
    """Return index-relative medication status and its semantic basis."""

    if (
        start is not None
        and end is not None
        and start.earliest > end.latest
    ):
        return "unknown", "conflicting_interval"

    if start is not None and start.earliest > index_date:
        return "not_started_at_index", "start_after_index"

    if end is not None and end.latest < index_date:
        return "ended_before_index", "end_before_index"

    if (
        start is not None
        and end is not None
        and start.latest <= index_date <= end.earliest
    ):
        return "active", "inclusive_interval_contains_index"

    if (
        start is not None
        and start.latest <= index_date
        and end is None
        and continuing == "yes"
        and source_date is not None
        and source_date <= index_date
    ):
        return "active", "open_interval_with_ongoing_indicator"

    return "unknown", "insufficient_temporal_information"


def is_missing(value: Any) -> bool:
    """Return whether an ADNI cell uses a recognized missing marker."""

    text = str(value or "").strip().upper()
    return text in MISSING_VALUES or MISSING_NUMBER_PATTERN.fullmatch(text) is not None


def typed_value(value: Any) -> str | int | float | None:
    """Preserve text and parse only unambiguous numeric cells."""

    text = str(value or "").strip()

    if is_missing(text):
        return None

    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)

    if re.fullmatch(
        r"[+-]?(?:\d+\.\d*|\.\d+)",
        text,
    ):
        return float(text)

    return text


EDUCATION_YEARS_MAX = 40


def education_years_value(value: Any) -> int | None:
    """Whole years of education from 0 to EDUCATION_YEARS_MAX, else None."""

    parsed = typed_value(value)

    if isinstance(parsed, float) and parsed.is_integer():
        parsed = int(parsed)

    if isinstance(parsed, int) and 0 <= parsed <= EDUCATION_YEARS_MAX:
        return parsed

    return None


def normalize_sex(value: Any) -> str:
    """Normalize the sex codes and labels of the cohort file and PTDEMOG."""

    text = str(value or "").strip().lower()
    mapping = {
        "1": "Male",
        "1.0": "Male",
        "m": "Male",
        "male": "Male",
        "2": "Female",
        "2.0": "Female",
        "f": "Female",
        "female": "Female",
    }
    return mapping.get(text, "Unknown")


def visit_code(values: dict[str, str]) -> str | None:
    """Prefer VISCODE2 per row, then fall back to VISCODE."""

    for column in ("VISCODE2", "VISCODE"):
        value = values.get(column, "").strip()

        if not is_missing(value):
            return value.lower()

    return None


def visit_month(code: str | None) -> int | None:
    """Convert ADNI visit codes to study months."""

    if code is None:
        return None

    normalized = code.strip().lower()

    if normalized in {"sc", "screening"}:
        return -1

    if normalized in {"bl", "baseline"}:
        return 0

    match = re.fullmatch(r"m0*(\d+)", normalized)

    if match:
        return int(match.group(1))

    return None


def normalized_visit(code: str | None) -> str | None:
    """Return a stable public visit identifier."""

    month = visit_month(code)

    if month == -1:
        return "screening"

    if month == 0:
        return "baseline"

    if month is not None:
        return f"month_{month:02d}"

    return code


def subtract_months(value: date, months: int) -> date:
    """Move a date back by calendar months, clamping to the month's end."""

    year, month_index = divmod(
        value.year * 12 + value.month - 1 - months,
        12,
    )
    month = month_index + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(value.day, last_day))


def score_is_missing(column: str, raw_value: Any) -> bool:
    """Apply the column-specific missing codes for a raw score cell."""

    value = typed_value(raw_value)

    if not isinstance(value, (int, float)):
        return False

    if column in MINUS_ONE_MISSING_COLUMNS and value == -1:
        return True

    if value in SCORE_MISSING_CODES.get(column, ()):
        return True

    maximum = SCORE_MAXIMUM_VALID.get(column)
    return maximum is not None and value > maximum


def is_cognitive_drug(medication_name: Any) -> bool:
    """Return whether a medication name is one of the cognitive drugs."""

    return COGNITIVE_DRUG_PATTERN.search(str(medication_name or "")) is not None


def inithealth_diagnosis_terms(*texts: Any) -> list[str]:
    """Return diagnosis or cognitive-state terms named in the given text."""

    terms: list[str] = []

    for text in texts:
        for match in INITHEALTH_DIAGNOSIS_PATTERN.finditer(str(text or "")):
            if match.group(0) not in terms:
                terms.append(match.group(0))

    return terms


def medication_current_at_index(
    *,
    index_date: date,
    start: MedicationDate | None,
    end: MedicationDate | None,
    continuing: str,
) -> tuple[bool, str]:
    """Decide whether a medication was current at the index date.

    Current means it started on or before the index date and had not ended
    before it. A start date whose possible range crosses the index date does
    not establish that it had started. ``CMCONT`` of no without an end date
    means the course had already stopped when the record was made.
    """

    if (
        start is not None
        and end is not None
        and start.earliest > end.latest
    ):
        return False, "conflicting_dates"

    if start is None:
        return False, "no_start_date"

    if start.earliest > index_date:
        return False, "started_after_index"

    if start.latest > index_date:
        return False, "start_date_spans_index"

    if end is not None:
        if end.latest < index_date:
            return False, "ended_before_index"

        return True, "current"

    if continuing == "no":
        return False, "not_continuing_without_end_date"

    return True, "current"


def _linear_percentile(values: list[float], fraction: float) -> float:
    """Return a percentile with linear interpolation between ranks."""

    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return (
        ordered[lower]
        + (ordered[upper] - ordered[lower]) * (position - lower)
    )


def _volume(row: dict[str, str], column: str) -> float | None:
    value = typed_value(row.get(column))
    return float(value) if isinstance(value, (int, float)) else None


def _hippocampal_asymmetry(row: dict[str, str]) -> float | None:
    left = _volume(row, MRI_OUTLIER_HIPPOCAMPUS[0])
    right = _volume(row, MRI_OUTLIER_HIPPOCAMPUS[1])

    if left is None or right is None or left <= 0 or right <= 0:
        return None

    return abs(left - right) / ((left + right) / 2)


@dataclass(frozen=True)
class MRIOutlierReference:
    """Population statistics behind the MRI outlier flag."""

    log_medians: dict[str, float]
    log_mads: dict[str, float]
    asymmetry_limit: float | None
    scan_count: int = 0
    missing_by_column: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[dict[str, str]],
    ) -> "MRIOutlierReference":
        """Compute the reference over all rows that did not fail QC."""

        logs: dict[str, list[float]] = defaultdict(list)
        asymmetries: list[float] = []
        scan_count = 0
        missing_by_column = dict.fromkeys(MRI_OUTLIER_COLUMNS, 0)

        for row in rows:
            if row.get("OVERALLQC", "").strip().lower() == "fail":
                continue

            scan_count += 1

            for column in MRI_OUTLIER_COLUMNS:
                volume = _volume(row, column)

                if volume is None:
                    missing_by_column[column] += 1
                elif volume > 0:
                    logs[column].append(math.log(volume))

            asymmetry = _hippocampal_asymmetry(row)

            if asymmetry is not None:
                asymmetries.append(asymmetry)

        medians = {
            column: statistics.median(values)
            for column, values in logs.items()
        }
        mads = {
            column: statistics.median(
                abs(value - medians[column])
                for value in values
            )
            for column, values in logs.items()
        }

        return cls(
            log_medians=medians,
            log_mads=mads,
            asymmetry_limit=(
                _linear_percentile(asymmetries, 0.995)
                if asymmetries
                else None
            ),
            scan_count=scan_count,
            missing_by_column=missing_by_column,
        )

    def is_outlier(self, row: dict[str, str]) -> bool:
        """Apply the robust-z and hippocampal-asymmetry rules to one scan."""

        for column in MRI_OUTLIER_COLUMNS:
            volume = _volume(row, column)

            if volume is None:
                continue

            if volume <= 0:
                return True

            scale = 1.4826 * self.log_mads.get(column, 0.0)

            if scale > 0:
                z_score = (
                    math.log(volume) - self.log_medians[column]
                ) / scale

                if abs(z_score) > MRI_OUTLIER_Z_LIMIT:
                    return True

        asymmetry = _hippocampal_asymmetry(row)
        return (
            asymmetry is not None
            and self.asymmetry_limit is not None
            and asymmetry > self.asymmetry_limit
        )


def normalized_cohort_row(cohort_row: dict[str, Any]) -> dict[str, str]:
    """Return a cohort row with upper-case keys and stripped text."""

    return {
        str(key).strip().upper(): str(value or "").strip()
        for key, value in cohort_row.items()
    }


def cohort_value(row: dict[str, str], *columns: str) -> str | None:
    """Return the first nonmissing value among the named cohort columns."""

    for column in columns:
        value = row.get(column, "")

        if not is_missing(value):
            return value

    return None


def parse_cohort_bool(value: Any) -> bool | None:
    """Parse an explicit boolean cohort flag; anything else is unknown."""

    normalized = str(value or "").strip().casefold()

    if normalized in {"1", "1.0", "true", "t", "yes", "y"}:
        return True

    if normalized in {"0", "0.0", "false", "f", "no", "n"}:
        return False

    return None


@dataclass(frozen=True)
class CohortIndex:
    """The index-visit fields of one cohort row.

    Reads the current ``INDEX_*`` columns and falls back to the older
    ``BASELINE_*`` columns, whose index visit is by definition ``bl``.
    """

    rid: str
    index_date: date | None
    viscode: str | None
    age: Any
    diagnosis: str | None

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "CohortIndex":
        current_format = "INDEX_DATE" in row
        viscode = (
            cohort_value(row, "INDEX_VISCODE")
            if current_format
            else "bl"
        )

        return cls(
            rid=normalize_rid(row.get("RID")),
            index_date=parse_adni_date(
                cohort_value(row, "INDEX_DATE", "BASELINE_DATE")
            ),
            viscode=viscode.lower() if viscode else None,
            age=typed_value(
                cohort_value(row, "INDEX_AGE", "BASELINE_AGE")
            ),
            diagnosis=cohort_value(
                row,
                "INDEX_DIAGNOSIS",
                "BASELINE_DIAGNOSIS",
            ),
        )


@dataclass
class HealthProblems:
    """Health-problem entries for one case, with counts for gold and reports."""

    entries: list[dict[str, Any]]
    dropped: Counter[str]
    masked_by_source: Counter[str]
    kept_by_source: Counter[str]
    no_description_by_category: Counter[str]


@dataclass(frozen=True)
class Education:
    """Years of education for the patient agent; provenance goes to gold."""

    years: int | None
    provenance: dict[str, Any] | None


@dataclass
class EcogItems:
    """ECog-Pt lines for the patient agent, with counts for gold and reports.

    ``item_count`` and ``rating_counts`` cover the rated items only, not the
    CONCERN line. ``status`` is "included" or why ``lines`` is empty.
    """

    lines: list[str]
    item_count: int
    rating_counts: dict[str, int]
    concern: str | None
    status: str

    @classmethod
    def empty(cls, status: str) -> "EcogItems":
        return cls(
            lines=[],
            item_count=0,
            rating_counts=dict.fromkeys(ECOG_RATING_PHRASES.values(), 0),
            concern=None,
            status=status,
        )


class ADNIDataAdapter:
    """Map raw ADNI tables into existing case and gold schemas."""

    def __init__(
        self,
        data_dir: str | Path,
        participant_ids: Iterable[str] | None = None,
        lookback_months: int = DEFAULT_LOOKBACK_MONTHS,
    ) -> None:
        if lookback_months < 0:
            raise ValueError("lookback_months cannot be negative.")

        self.data_dir = Path(data_dir)
        self.lookback_months = lookback_months
        self._mri_reference: MRIOutlierReference | None = None

        if not self.data_dir.is_dir():
            raise FileNotFoundError(
                f"ADNI data directory does not exist: {self.data_dir}"
            )

        self.participant_ids = (
            {
                normalize_rid(participant_id)
                for participant_id in participant_ids
            }
            if participant_ids is not None
            else None
        )
        self.table_paths = self._discover_tables()
        self.dictionary_path = self._discover_dictionary()
        self.dictionary = FilteredDataDictionary(
            self.dictionary_path,
            DICTIONARY_FIELDS,
        )
        self._table_cache: dict[
            str,
            dict[str, list[SourceRow]],
        ] = {}

    def build_case(
        self,
        cohort_row: dict[str, str],
    ) -> AgentCase:
        """Build one tool-visible case using the cohort index date."""

        row = normalized_cohort_row(cohort_row)
        cohort = CohortIndex.from_row(row)
        rid = cohort.rid

        if not rid:
            raise ValueError("Cohort row is missing RID.")

        index_date = cohort.index_date

        if index_date is None:
            raise ValueError(
                f"Cohort RID {rid!r} has no parseable index date."
            )

        age = cohort.age

        if not isinstance(age, (int, float)) or isinstance(age, bool):
            raise ValueError(
                f"Cohort RID {rid!r} has no numeric index age."
            )

        case_id = f"adni_{rid}"
        demographics = self._build_demographics(rid, index_date)
        education = self.education(rid, index_date, row)
        clinical_history = self._build_clinical_history(
            rid,
            index_date,
        )
        cognitive, cognitive_longitudinal = (
            self._build_cognitive_data(
                rid,
                index_date,
                cohort.viscode,
            )
        )
        mri, mri_longitudinal = self._build_mri_data(
            rid,
            index_date,
        )
        biomarkers, biomarker_longitudinal = (
            self._build_biomarkers(rid, index_date)
        )
        ecog = self.ecog_items(
            rid,
            index_date,
            cohort.viscode,
            cohort_value(row, "PHASE"),
        )

        longitudinal: dict[str, Any] = {}

        if cognitive_longitudinal:
            longitudinal["cognitive"] = cognitive_longitudinal

        if mri_longitudinal:
            longitudinal["mri"] = mri_longitudinal

        if biomarker_longitudinal:
            longitudinal["biomarkers"] = biomarker_longitudinal

        availability = {
            "demographics": bool(demographics),
            "clinical_history": bool(clinical_history),
            "cognitive_assessments": bool(cognitive),
            "mri_features": bool(mri),
            "csf_biomarkers": biomarkers.get("csf") is not None,
            "amyloid_pet": biomarkers.get("amyloid_pet") is not None,
            "tau_pet": biomarkers.get("tau_pet") is not None,
            "longitudinal_data": has_prior_visit_values(longitudinal),
        }

        return AgentCase(
            case_id=case_id,
            source="adni",
            patient_visible=PatientVisibleData(
                case_id=case_id,
                age=math.floor(age),
                sex=normalize_sex(row.get("SEX")),
                education_years=education.years,
                ecog_items=ecog.lines,
            ),
            tool_data=ToolAccessibleData(
                data_availability=availability,
                demographics=demographics,
                clinical_history=clinical_history,
                cognitive_assessments=cognitive,
                mri_features=mri,
                biomarkers=biomarkers,
                longitudinal_data=longitudinal,
                genetics=self._build_genetics(rid),
            ),
        )

    def build_gold(
        self,
        cohort_row: dict[str, str],
        case: AgentCase | None = None,
    ) -> GoldEvaluationData:
        """Build hidden evaluation data from the cohort row.

        The gold diagnosis is always the cohort's. DXSUM is only read for the
        cross-check, using diagnoses on or before the index date.
        """

        row = normalized_cohort_row(cohort_row)
        cohort = CohortIndex.from_row(row)
        rid = cohort.rid
        index_date = cohort.index_date

        if not rid or index_date is None:
            raise ValueError(
                "Cohort row requires RID and an index date for gold."
            )

        if case is None:
            case = self.build_case(cohort_row)

        required_tools = ["check_data_availability", "ask_patient"]
        optional_tools: list[str] = []
        availability = case.tool_data.data_availability

        if availability.get("cognitive_assessments"):
            required_tools.append("get_cognitive_assessments")

        if availability.get("clinical_history"):
            optional_tools.append("get_clinical_history")

        if availability.get("mri_features"):
            optional_tools.append("get_mri_features")

        if any(
            availability.get(name)
            for name in (
                "csf_biomarkers",
                "amyloid_pet",
                "tau_pet",
            )
        ):
            optional_tools.append("get_biomarkers")

        if availability.get("longitudinal_data"):
            optional_tools.append("get_prior_visits")

        required_tools.append("submit_report")
        health_problems = self.health_problems(rid, index_date)
        education = self.education(rid, index_date, row)
        ecog = self.ecog_items(
            rid,
            index_date,
            cohort.viscode,
            cohort_value(row, "PHASE"),
        )
        selected_scan = self._selected_index_scan(rid, index_date)
        cohort_mri_date = parse_adni_date(row.get("INDEX_MRI_DATE"))

        return GoldEvaluationData(
            case_id=case.case_id,
            gold_cognitive_state=self._cohort_diagnosis(cohort.diagnosis),
            gold_progression=GoldProgression(
                dx_at_24m=self._cohort_diagnosis(row.get("DX_AT_24M")),
                dx_at_36m=self._cohort_diagnosis(row.get("DX_AT_36M")),
                converted_24m=parse_cohort_bool(row.get("CONVERTED_24M")),
            ),
            gold_amyloid_status=None,
            gold_tau_status=None,
            required_tools=required_tools,
            optional_tools=optional_tools,
            forbidden_tools=[],
            index_viscode=cohort.viscode,
            index_date=index_date.isoformat(),
            prev_diagnosis=self._cohort_diagnosis(
                row.get("PREV_DIAGNOSIS")
            ),
            changed_since_prev=parse_cohort_bool(
                row.get("CHANGED_SINCE_PREV")
            ),
            has_mri_outlier=parse_cohort_bool(row.get("HAS_MRI_OUTLIER")),
            mri_outlier_triggers=cohort_value(
                row,
                "MRI_OUTLIER_TRIGGERS",
            ),
            selected_for=cohort_value(row, "SELECTED_FOR"),
            phase=cohort_value(row, "PHASE"),
            dxsum_diagnosis_at_index=self._dxsum_diagnosis_at(
                rid,
                index_date,
            ),
            index_mri_date=(
                cohort_mri_date.isoformat()
                if cohort_mri_date is not None
                else None
            ),
            selected_mri_scan_date=(
                self._row_date(selected_scan).isoformat()
                if selected_scan is not None
                else None
            ),
            selected_mri_scan_flagged=self.selected_scan_is_outlier(
                rid,
                index_date,
            ),
            selected_mri_acquisition_match=(
                self.selected_scan_acquisition_match(rid, index_date)
            ),
            pet_qc_effects=self.pet_qc_effects(rid, index_date),
            health_problems_masked_by_source=dict(
                sorted(health_problems.masked_by_source.items())
            ),
            health_problems_kept_by_source=dict(
                sorted(health_problems.kept_by_source.items())
            ),
            health_problems_dropped={
                reason: health_problems.dropped[reason]
                for reason in HEALTH_PROBLEM_DROP_REASONS
            },
            health_problems_no_description_by_category=dict(
                sorted(health_problems.no_description_by_category.items())
            ),
            education_recorded=education.years is not None,
            education_provenance=education.provenance,
            ecog_available=bool(ecog.lines),
            ecog_item_count=ecog.item_count,
            ecog_rating_counts=ecog.rating_counts,
        )

    def _dxsum_diagnosis_at(
        self,
        rid: str,
        index_date: date,
    ) -> str | None:
        """Return the latest DXSUM diagnosis on or before the index date.

        A later diagnosis is never used, so a missing value stays missing.
        """

        return self._diagnosis(
            self._select_latest(
                (
                    source_row
                    for source_row in self._eligible_rows(
                        "dxsum",
                        rid,
                        index_date,
                    )
                    if self._diagnosis(source_row) is not None
                ),
                ("DIAGNOSIS",),
            )
        )

    def _discover_tables(self) -> dict[str, Path]:
        csv_paths = sorted(self.data_dir.rglob("*.csv"))
        discovered: dict[str, Path] = {}

        for key, prefixes in TABLE_PREFIXES.items():
            candidates = [
                path
                for path in csv_paths
                if path.stem.upper().startswith(prefixes)
                and "COHORT" not in path.stem.upper()
            ]

            if candidates:
                discovered[key] = max(
                    candidates,
                    key=self._release_key,
                )

        return discovered

    def _discover_dictionary(self) -> Path | None:
        """Find the newest ADNI data-dictionary CSV, if supplied."""

        candidates = [
            path
            for path in self.data_dir.rglob("*.csv")
            if path.stem.upper().startswith("DATADIC")
        ]

        if not candidates:
            return None

        return max(candidates, key=self._release_key)

    @staticmethod
    def _release_key(path: Path) -> tuple[int, int, str]:
        match = re.search(
            r"(\d{1,2}[A-Za-z]{3}\d{4})",
            path.stem,
        )

        if match:
            try:
                parsed = datetime.strptime(
                    match.group(1),
                    "%d%b%Y",
                )
                return (1, int(parsed.timestamp()), str(path))
            except ValueError:
                pass

        return (0, 0, str(path))

    def _load_table(
        self,
        table_key: str,
    ) -> dict[str, list[SourceRow]]:
        if table_key in self._table_cache:
            return self._table_cache[table_key]

        indexed: dict[str, list[SourceRow]] = defaultdict(list)
        path = self.table_paths.get(table_key)

        if path is not None:
            for row_number, values in enumerate(
                read_csv_rows(path),
                start=2,
            ):
                rid = normalize_rid(values.get("RID"))

                if not rid:
                    continue

                if (
                    self.participant_ids is not None
                    and rid not in self.participant_ids
                ):
                    continue

                indexed[rid].append(
                    SourceRow(
                        table_key=table_key,
                        source_table=path.name,
                        row_number=row_number,
                        values=values,
                    )
                )

        result = dict(indexed)
        self._table_cache[table_key] = result
        return result

    def _rows(
        self,
        table_key: str,
        rid: str,
    ) -> list[SourceRow]:
        return list(self._load_table(table_key).get(rid, []))

    def _row_date(self, source_row: SourceRow) -> date | None:
        for column in DATE_COLUMNS.get(source_row.table_key, ()):
            parsed = parse_adni_date(source_row.values.get(column))

            if parsed is not None:
                return parsed

        return None

    def _eligible_rows(
        self,
        table_key: str,
        rid: str,
        cutoff: date,
    ) -> list[SourceRow]:
        return [
            source_row
            for source_row in self._rows(table_key, rid)
            if (
                self._row_date(source_row) is not None
                and self._row_date(source_row) <= cutoff
            )
        ]

    def _lookback_start(self, cutoff: date) -> date:
        return subtract_months(cutoff, self.lookback_months)

    def _within_lookback(
        self,
        rows: Iterable[SourceRow],
        cutoff: date,
    ) -> list[SourceRow]:
        """Keep rows new enough to be labelled as the index view."""

        start = self._lookback_start(cutoff)
        return [
            source_row
            for source_row in rows
            if self._row_date(source_row) >= start
        ]

    def _index_view_rows(
        self,
        table_key: str,
        rid: str,
        cutoff: date,
    ) -> list[SourceRow]:
        return self._within_lookback(
            self._eligible_rows(table_key, rid, cutoff),
            cutoff,
        )

    def _selection_key(
        self,
        source_row: SourceRow,
        mapped_columns: Iterable[str],
    ) -> tuple[date, int, int, datetime, int]:
        row_date = self._row_date(source_row) or date.min
        month = visit_month(visit_code(source_row.values))
        completeness = sum(
            not is_missing(source_row.values.get(column))
            and not score_is_missing(
                column,
                source_row.values.get(column),
            )
            for column in mapped_columns
        )
        update = parse_adni_date(
            source_row.values.get("UPDATE_STAMP")
            or source_row.values.get("USERDATE2")
            or source_row.values.get("USERDATE")
        )
        update_datetime = datetime.combine(
            update or date.min,
            datetime.min.time(),
        )

        return (
            row_date,
            month if month is not None else -2,
            completeness,
            update_datetime,
            -source_row.row_number,
        )

    def _select_latest(
        self,
        rows: Iterable[SourceRow],
        mapped_columns: Iterable[str],
    ) -> SourceRow | None:
        candidates = list(rows)

        if not candidates:
            return None

        return max(
            candidates,
            key=lambda source_row: self._selection_key(
                source_row,
                mapped_columns,
            ),
        )

    def _select_earliest(
        self,
        rows: Iterable[SourceRow],
        mapped_columns: Iterable[str],
    ) -> SourceRow | None:
        candidates = list(rows)

        if not candidates:
            return None

        earliest_date = min(
            self._row_date(source_row) or date.max
            for source_row in candidates
        )
        earliest = [
            source_row
            for source_row in candidates
            if (self._row_date(source_row) or date.max) == earliest_date
        ]
        return self._select_latest(earliest, mapped_columns)

    def _provenance(
        self,
        source_row: SourceRow,
        source_column: str,
    ) -> dict[str, Any]:
        row_date = self._row_date(source_row)
        provenance: dict[str, Any] = {
            "source_table": source_row.source_table,
            "source_column": source_column,
            "source_visit": visit_code(source_row.values),
            "source_date": (
                row_date.isoformat()
                if row_date is not None
                else None
            ),
        }

        image_uid = typed_value(source_row.values.get("IMAGEUID"))

        if image_uid is not None:
            provenance["image_uid"] = image_uid

        return provenance

    def _dictionary_table(self, source_row: SourceRow) -> str | None:
        if source_row.table_key == "csf":
            version = self._csf_table_version(source_row)

            if version in {"UPENNBIOMK10", "UPENNBIOMK12_2020"}:
                return version

        return DICTIONARY_TABLE_BY_KEY.get(source_row.table_key)

    @staticmethod
    def _csf_table_version(source_row: SourceRow) -> str:
        """Return an explicit Elecsys source-table release identifier."""

        stem = Path(source_row.source_table).stem.upper()

        if stem.startswith("UPENNBIOMK12_2020"):
            return "UPENNBIOMK12_2020"

        if stem.startswith("UPENNBIOMK10"):
            return "UPENNBIOMK10"

        return stem

    def _decode_value(
        self,
        source_row: SourceRow,
        source_column: str,
    ) -> str | None:
        table = self._dictionary_table(source_row)

        if table is None:
            return None

        return self.dictionary.decode(
            table,
            source_column,
            source_row.values.get(source_column),
            source_row.values.get("PHASE"),
        )

    def _binary_semantic(
        self,
        source_row: SourceRow,
        source_column: str,
    ) -> str:
        """Return yes/no/unknown without guessing undocumented codes."""

        return normalize_binary_meaning(
            source_row.values.get(source_column),
            self._decode_value(source_row, source_column),
        )

    @staticmethod
    def _merge_semantic(existing: str, incoming: str) -> str:
        """Merge duplicate semantic reports without hiding conflicts."""

        if incoming == "unknown":
            return existing

        if existing == "unknown" or existing == incoming:
            return incoming

        return "unknown"

    def _aggregate_binary_history(
        self,
        rows: Iterable[SourceRow],
        source_column: str,
    ) -> str:
        """Aggregate explicitly documented disease fields across records."""

        reports = [
            self._binary_semantic(source_row, source_column)
            for source_row in rows
            if not is_missing(source_row.values.get(source_column))
        ]

        if not reports:
            return "unknown"

        if "yes" in reports:
            return "yes"

        if "unknown" in reports:
            return "unknown"

        return "no"

    def _field_metadata(
        self,
        source_row: SourceRow,
        field_map: dict[str, str],
    ) -> dict[str, dict[str, str]]:
        table = self._dictionary_table(source_row)

        if table is None:
            return {}

        metadata: dict[str, dict[str, str]] = {}

        for normalized_name, source_column in field_map.items():
            if is_missing(source_row.values.get(source_column)):
                continue

            field_metadata = self.dictionary.metadata(
                table,
                source_column,
                source_row.values.get("PHASE"),
            )

            if field_metadata:
                metadata[normalized_name] = field_metadata

        return metadata

    def _map_fields(
        self,
        source_row: SourceRow,
        field_map: dict[str, str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        values: dict[str, Any] = {}
        provenance: dict[str, Any] = {}

        for normalized_name, source_column in field_map.items():
            raw_value = source_row.values.get(source_column)
            value = typed_value(raw_value)

            if value is None or score_is_missing(source_column, raw_value):
                continue

            values[normalized_name] = value
            provenance[normalized_name] = self._provenance(
                source_row,
                source_column,
            )

        return values, provenance

    def _build_demographics(
        self,
        rid: str,
        cutoff: date,
    ) -> dict[str, Any]:
        """Index visit and marital status, for tool-side use only.

        Education is not stored here: only the patient agent has it (see
        education()).
        """

        result: dict[str, Any] = {}
        provenance: dict[str, Any] = {}
        registry_rows = self._eligible_rows("registry", rid, cutoff)
        exact_registry_rows = [
            source_row
            for source_row in registry_rows
            if self._row_date(source_row) == cutoff
        ]
        registry_row = self._select_latest(
            exact_registry_rows or registry_rows,
            ("VISCODE2", "VISCODE", "PHASE"),
        )

        result["index_visit_date"] = cutoff.isoformat()

        if registry_row is not None:
            source_visit = visit_code(registry_row.values)

            if source_visit is not None:
                result["index_visit_source_code"] = source_visit
                source_column = (
                    "VISCODE2"
                    if not is_missing(
                        registry_row.values.get("VISCODE2")
                    )
                    else "VISCODE"
                )
                provenance[
                    "index_visit_source_code"
                ] = self._provenance(
                    registry_row,
                    source_column,
                )

            provenance["index_visit_date"] = self._provenance(
                registry_row,
                "EXAMDATE",
            )
        else:
            provenance["index_visit_date"] = {
                "source_table": "cohort",
                "source_column": "index_date",
                "source_date": cutoff.isoformat(),
            }

        demographic_rows = self._eligible_rows("ptdemog", rid, cutoff)

        marital_row = self._select_latest(
            (
                source_row
                for source_row in demographic_rows
                if integer_code_text(source_row.values.get("PTMARRY"))
                in MARITAL_STATUS_CODES
            ),
            ("PTMARRY",),
        )
        result["marital_status"] = None

        if marital_row is not None:
            result["marital_status"] = MARITAL_STATUS_CODES[
                integer_code_text(marital_row.values.get("PTMARRY"))
            ]
            provenance["marital_status"] = self._provenance(
                marital_row,
                "PTMARRY",
            )

        if provenance:
            result["provenance"] = provenance

        return result

    def education(
        self,
        rid: str,
        cutoff: date,
        cohort_row: dict[str, str],
    ) -> Education:
        """Years of education for the patient agent, with provenance for gold.

        The latest eligible PTDEMOG row with a valid PTEDUCAT wins; otherwise
        the cohort's EDUCATION. A value counts only if it is a whole number
        from 0 to 40. No tool and no tool_data section holds this value.
        """

        education_row = self._select_latest(
            (
                source_row
                for source_row in self._eligible_rows("ptdemog", rid, cutoff)
                if education_years_value(source_row.values.get("PTEDUCAT"))
                is not None
            ),
            ("PTEDUCAT",),
        )

        if education_row is not None:
            return Education(
                years=education_years_value(
                    education_row.values.get("PTEDUCAT")
                ),
                provenance=self._provenance(education_row, "PTEDUCAT"),
            )

        cohort_years = education_years_value(cohort_row.get("EDUCATION"))

        if cohort_years is not None:
            return Education(
                years=cohort_years,
                provenance={
                    "source_table": "cohort",
                    "source_column": "education",
                    "source_date": cutoff.isoformat(),
                },
            )

        return Education(years=None, provenance=None)

    def health_problems(self, rid: str, cutoff: date) -> HealthProblems:
        """Build the health-problem list from RECMHIST and INITHEALTH.

        Rows are dated by VISDATE only. Each entry is a description, a common
        body-system label, an onset year, whether it was current when
        recorded, and how many months before the index it was recorded.
        Entries match on (body system, normalized description); a
        de-duplicated entry takes every field from the kept row. Entries are matched across both
        tables by description alone, ignoring case and surrounding spaces,
        because the two tables number body systems differently.
        """

        dropped: Counter[str] = Counter()
        masked_by_source: Counter[str] = Counter()
        no_description: Counter[str] = Counter()
        candidates: list[tuple[tuple[Any, ...], str, dict[str, Any]]] = []

        for table_key, columns in HEALTH_PROBLEM_SOURCES.items():
            source = columns["table"]

            for source_row in self._rows(table_key, rid):
                visit_date = self._row_date(source_row)

                if visit_date is None:
                    dropped["no_visdate"] += 1
                    continue

                if visit_date > cutoff:
                    dropped["after_index"] += 1
                    continue

                description = str(
                    typed_value(source_row.values.get(columns["description"]))
                    or ""
                ).strip()

                if not description:
                    dropped["no_description"] += 1
                    category = integer_code_text(
                        source_row.values.get(columns["category"])
                    )
                    no_description[
                        f"{source}:{category or 'no_category'}"
                    ] += 1
                    continue

                if inithealth_diagnosis_terms(description):
                    dropped["masked"] += 1
                    masked_by_source[source] += 1
                    continue

                onset = parse_onset_date(
                    source_row.values.get(columns["onset"])
                )

                if onset is not None and onset.earliest > cutoff:
                    dropped["onset_after_index"] += 1
                    continue

                current = None

                if not is_missing(source_row.values.get(columns["current"])):
                    meaning = self._binary_semantic(
                        source_row,
                        columns["current"],
                    )
                    current = None if meaning == "unknown" else meaning

                body_system = BODY_SYSTEM_LABELS[table_key].get(
                    integer_code_text(
                        source_row.values.get(columns["category"])
                    )
                )

                if (
                    table_key == "inithealth"
                    and integer_code_text(source_row.values.get("IHSURG"))
                    == "1"
                ):
                    body_system = SURGERY

                entry = {
                    "description": description,
                    "body_system": body_system,
                    "onset_year": (
                        onset.earliest.year if onset is not None else None
                    ),
                    # As recorded on the row's VISDATE, not at the index.
                    "current_when_recorded": current,
                    "recorded_months_before_index": self._prior_timing(
                        visit_date,
                        cutoff,
                    )["months_before_index"],
                }
                # Latest VISDATE wins. On a tie, the row recording more wins,
                # then file order, so the result is deterministic.
                rank = (
                    visit_date,
                    (entry["onset_year"] is not None)
                    + (entry["current_when_recorded"] is not None),
                    table_key,
                    source_row.row_number,
                )
                candidates.append((rank, source, entry))

        kept: dict[
            tuple[str | None, str],
            tuple[tuple[Any, ...], str, dict[str, Any]],
        ] = {}

        for candidate in candidates:
            key = (
                candidate[2]["body_system"],
                normalize_description(candidate[2]["description"]),
            )

            if key in kept:
                dropped["duplicate"] += 1

                if candidate[0] <= kept[key][0]:
                    continue

            kept[key] = candidate

        entries = sorted(
            (entry for _, _, entry in kept.values()),
            key=lambda entry: (
                entry["onset_year"] is None,
                entry["onset_year"] or 0,
                entry["description"].casefold(),
            ),
        )

        return HealthProblems(
            entries=entries,
            dropped=dropped,
            masked_by_source=masked_by_source,
            kept_by_source=Counter(source for _, source, _ in kept.values()),
            no_description_by_category=no_description,
        )

    def health_problem_review(
        self,
        rid: str,
        cutoff: date,
    ) -> list[tuple[str, str, list[str]]]:
        """List (source table, description, matched terms) for review.

        For manual review only; the source table never goes in a case.
        """

        return [
            (
                columns["table"],
                source_row.values.get(columns["description"], ""),
                inithealth_diagnosis_terms(
                    source_row.values.get(columns["description"])
                ),
            )
            for table_key, columns in HEALTH_PROBLEM_SOURCES.items()
            for source_row in self._eligible_rows(table_key, rid, cutoff)
        ]

    def _medication_rows(
        self,
        rid: str,
        cutoff: date,
    ) -> list[SourceRow]:
        """Return the latest record for each medication name, by name."""

        medication_by_name: dict[str, SourceRow] = {}

        for source_row in self._eligible_rows(
            "medications",
            rid,
            cutoff,
        ):
            medication = str(
                typed_value(source_row.values.get("CMMED")) or ""
            ).strip()

            if not medication:
                continue

            key = medication.casefold()
            previous = medication_by_name.get(key)

            if previous is None or self._selection_key(
                source_row,
                ("CMMED", "CMCONT", "CMBGN", "CMEND"),
            ) > self._selection_key(
                previous,
                ("CMMED", "CMCONT", "CMBGN", "CMEND"),
            ):
                medication_by_name[key] = source_row

        return sorted(
            medication_by_name.values(),
            key=lambda item: item.values.get("CMMED", "").casefold(),
        )

    def _medication_dates(
        self,
        source_row: SourceRow,
    ) -> tuple[MedicationDate | None, MedicationDate | None, str]:
        """Read start, end and continuing, using derived years if needed."""

        start = parse_medication_date(
            source_row.values.get("CMBGN")
        ) or parse_medication_date(
            integer_code_text(source_row.values.get("CMBGNYR_DRVD"))
        )
        end = parse_medication_date(
            source_row.values.get("CMEND")
        ) or parse_medication_date(
            integer_code_text(source_row.values.get("CMENDYR_DRVD"))
        )
        return (
            start,
            end,
            self._binary_semantic(source_row, "CMCONT"),
        )

    def excluded_medications(
        self,
        rid: str,
        cutoff: date,
    ) -> list[tuple[str, str]]:
        """List (reason, name) for medications left out of the index view."""

        excluded: list[tuple[str, str]] = []

        for source_row in self._medication_rows(rid, cutoff):
            start, end, continuing = self._medication_dates(source_row)
            current, reason = medication_current_at_index(
                index_date=cutoff,
                start=start,
                end=end,
                continuing=continuing,
            )

            if not current:
                excluded.append((reason, source_row.values["CMMED"]))

        return excluded

    def _build_clinical_history(
        self,
        rid: str,
        cutoff: date,
    ) -> dict[str, Any]:
        """Build history from records on or before cutoff, with no lookback.

        These are cumulative records rather than repeat measurements that
        can go stale.
        """

        result: dict[str, Any] = {}
        provenance: dict[str, Any] = {}
        health_problems = self.health_problems(rid, cutoff).entries

        if health_problems:
            result["health_problems"] = health_problems

        family_rows = self._eligible_rows("fhq", rid, cutoff)
        parental_rows = self._eligible_rows("famhxpar", rid, cutoff)
        sibling_rows = self._eligible_rows("famhxsib", rid, cutoff)

        if family_rows or parental_rows or sibling_rows:
            family_history = {
                "mother": {
                    "dementia": "unknown",
                    "alzheimers_disease": "unknown",
                },
                "father": {
                    "dementia": "unknown",
                    "alzheimers_disease": "unknown",
                },
                "siblings": {
                    "has_siblings": "unknown",
                    "dementia": "unknown",
                    "alzheimers_disease": "unknown",
                },
            }

            if family_rows:
                family_history["mother"]["dementia"] = (
                    self._aggregate_binary_history(family_rows, "FHQMOM")
                )
                family_history["mother"]["alzheimers_disease"] = (
                    self._aggregate_binary_history(family_rows, "FHQMOMAD")
                )
                family_history["father"]["dementia"] = (
                    self._aggregate_binary_history(family_rows, "FHQDAD")
                )
                family_history["father"]["alzheimers_disease"] = (
                    self._aggregate_binary_history(family_rows, "FHQDADAD")
                )
                family_history["siblings"]["has_siblings"] = (
                    self._aggregate_binary_history(family_rows, "FHQSIB")
                )

            if parental_rows:
                for relative, concept, column in (
                    ("mother", "dementia", "MOTHDEM"),
                    ("mother", "alzheimers_disease", "MOTHAD"),
                    ("father", "dementia", "FATHDEM"),
                    ("father", "alzheimers_disease", "FATHAD"),
                ):
                    family_history[relative][concept] = (
                        self._merge_semantic(
                            family_history[relative][concept],
                            self._aggregate_binary_history(
                                parental_rows,
                                column,
                            ),
                        )
                    )

            if sibling_rows:
                family_history["siblings"]["dementia"] = (
                    self._aggregate_binary_history(
                        sibling_rows,
                        "SIBDEMENT",
                    )
                )
                family_history["siblings"]["alzheimers_disease"] = (
                    self._aggregate_binary_history(
                        sibling_rows,
                        "SIBAD",
                    )
                )
            elif (
                family_history["siblings"]["has_siblings"] == "no"
            ):
                family_history["siblings"]["dementia"] = (
                    "not_applicable"
                )
                family_history["siblings"]["alzheimers_disease"] = (
                    "not_applicable"
                )

            result["family_history"] = family_history

        medication_records: list[dict[str, Any]] = []

        for source_row in self._medication_rows(rid, cutoff):
            source_date = self._row_date(source_row)
            start, end, continuing = self._medication_dates(source_row)
            current, _ = medication_current_at_index(
                index_date=cutoff,
                start=start,
                end=end,
                continuing=continuing,
            )

            if not current:
                continue

            status, status_basis = medication_status_at_index(
                index_date=cutoff,
                start=start,
                end=end,
                continuing=continuing,
                source_date=source_date,
            )
            status_summaries = {
                "active": "Active at the index visit.",
                "ended_before_index": (
                    "Ended before the index visit."
                ),
                "not_started_at_index": (
                    "Not started at the index visit."
                ),
                "unknown": (
                    "Status at the index visit is unknown."
                ),
            }
            medication_record: dict[str, Any] = {
                "name": source_row.values["CMMED"],
                "status_at_index": status,
                "status_summary": status_summaries[status],
                "status_basis": status_basis,
            }
            medication_provenance: dict[str, Any] = {
                "name": self._provenance(source_row, "CMMED"),
                "status_at_index": {
                    "source_table": source_row.source_table,
                    "source_visit": visit_code(source_row.values),
                    "source_record_date": (
                        source_date.isoformat()
                        if source_date is not None
                        else None
                    ),
                    "derivation": status_basis,
                },
            }

            if start is not None and start.latest <= cutoff:
                medication_record["start_date"] = start.display
                medication_provenance["start_date"] = self._provenance(
                    source_row,
                    "CMBGN",
                )

            if end is not None and end.latest <= cutoff:
                medication_record["end_date"] = end.display
                medication_provenance["end_date"] = self._provenance(
                    source_row,
                    "CMEND",
                )

            medication_record["provenance"] = medication_provenance
            medication_records.append(medication_record)

        if medication_records:
            result["medication_records"] = medication_records

        if result:
            result["visit"] = INDEX_VISIT_LABEL
            result["index_date"] = cutoff.isoformat()

        if provenance:
            result["provenance"] = provenance

        return result

    def _map_cognitive(
        self,
        source_row: SourceRow,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Map one cognitive row, adding the derived RAVLT immediate total."""

        values, provenance = self._map_fields(
            source_row,
            COGNITIVE_FIELDS[source_row.table_key],
        )

        if source_row.table_key != "neurobat":
            return values, provenance

        trials = [
            None
            if score_is_missing(column, source_row.values.get(column))
            else typed_value(source_row.values.get(column))
            for column in RAVLT_TRIAL_COLUMNS
        ]

        if all(isinstance(trial, (int, float)) for trial in trials):
            row_date = self._row_date(source_row)
            values["ravlt_immediate"] = sum(trials)
            provenance["ravlt_immediate"] = {
                "source_table": source_row.source_table,
                "source_columns": list(RAVLT_TRIAL_COLUMNS),
                "source_visit": visit_code(source_row.values),
                "source_date": (
                    row_date.isoformat()
                    if row_date is not None
                    else None
                ),
                "derivation": "sum of the five learning trials",
            }

        return values, provenance

    def _index_visit_rank(
        self,
        source_row: SourceRow,
        cutoff: date,
        index_viscode: str | None,
    ) -> int | None:
        """Rank a cognitive row as a candidate for the index view.

        3: visit code equals the index visit code, at any date gap.
        2: screening row up to 90 days before a baseline index.
        1: within 30 days of the index date, either side.
        0: another row inside the lookback window.
        None: not eligible for the index view.
        """

        row_date = self._row_date(source_row)

        if row_date is None:
            return None

        code = visit_code(source_row.values)
        days_before = (cutoff - row_date).days

        if index_viscode is not None and code is not None:
            index_month = visit_month(index_viscode)

            if code == index_viscode or (
                index_month is not None
                and visit_month(code) == index_month
            ):
                return 3

            if (
                index_month == 0
                and visit_month(code) == -1
                and 0 <= days_before <= SCREENING_WINDOW_DAYS
            ):
                return 2

        if abs(days_before) <= SAME_VISIT_WINDOW_DAYS:
            return 1

        if 0 <= days_before and row_date >= self._lookback_start(cutoff):
            return 0

        return None

    def _select_index_cognitive(
        self,
        table_key: str,
        rid: str,
        cutoff: date,
        index_viscode: str | None,
    ) -> tuple[SourceRow | None, bool]:
        """Select the index-view row and whether it is the index visit."""

        field_map = COGNITIVE_FIELDS[table_key]
        columns = [
            *field_map.values(),
            *(RAVLT_TRIAL_COLUMNS if table_key == "neurobat" else ()),
        ]
        best: SourceRow | None = None
        best_key: tuple[Any, ...] | None = None
        best_rank = -1

        for source_row in self._rows(table_key, rid):
            rank = self._index_visit_rank(
                source_row,
                cutoff,
                index_viscode,
            )

            if rank is None or not self._map_cognitive(source_row)[0]:
                continue

            days_before = (cutoff - self._row_date(source_row)).days
            key = (
                rank,
                -abs(days_before),
                days_before >= 0,
                self._selection_key(source_row, columns),
            )

            if best_key is None or key > best_key:
                best, best_key, best_rank = source_row, key, rank

        return best, best_rank >= 1

    def _ecog_wording(self, column: str, phase: str) -> str | None:
        """Return one item's cleaned wording for this phase, if it is an item.

        A field the dictionary marks as removed is not an item.
        """

        definition = self.dictionary.phase_definition(
            ECOG_TABLE,
            column,
            phase,
        )

        if definition is None or not definition.text:
            return None

        if definition.text.casefold().startswith(ECOG_REMOVED_FIELD_PREFIX):
            return None

        return clean_ecog_wording(definition.text) or None

    def ecog_items(
        self,
        rid: str,
        cutoff: date,
        index_viscode: str | None,
        cohort_phase: str | None = None,
    ) -> EcogItems:
        """Decode the index-visit ECog-Pt row into patient-agent lines.

        The row is chosen like the other cognitive tests, but only at the
        index visit: same visit code, within 30 days, or screening up to 90
        days before a baseline index. A row with no valid item never counts.
        """

        index_rows = [
            source_row
            for source_row in self._rows("ecog", rid)
            if (
                self._index_visit_rank(source_row, cutoff, index_viscode)
                or 0
            )
            >= 1
        ]

        if not index_rows:
            return EcogItems.empty("no_index_row")

        usable = [
            source_row
            for source_row in index_rows
            if any(
                ecog_rating(source_row.values.get(column)) is not None
                for column in ECOG_ITEM_COLUMNS
            )
        ]

        if not usable:
            return EcogItems.empty("all_items_missing")

        def key(source_row: SourceRow) -> tuple[Any, ...]:
            days_before = (cutoff - self._row_date(source_row)).days
            return (
                self._index_visit_rank(source_row, cutoff, index_viscode),
                -abs(days_before),
                days_before >= 0,
                self._selection_key(source_row, ECOG_ITEM_COLUMNS),
            )

        selected = max(usable, key=key)
        phase = normalize_phase(
            selected.values.get("PHASE")
        ) or normalize_phase(cohort_phase)

        if phase not in ECOG_PHASES:
            return EcogItems.empty("unknown_phase")

        result = EcogItems.empty("included")
        has_wording = False

        for column in ECOG_ITEM_COLUMNS:
            wording = self._ecog_wording(column, phase)
            has_wording = has_wording or wording is not None
            rating = ecog_rating(selected.values.get(column))

            if wording is None or rating is None:
                continue

            result.lines.append(f"{wording}: {rating}")
            result.rating_counts[rating] += 1

        result.item_count = len(result.lines)

        if not result.lines:
            return EcogItems.empty(
                "all_items_missing" if has_wording else "no_dictionary_wording"
            )

        result.concern = ECOG_CONCERN_ANSWERS.get(
            integer_code_text(selected.values.get(ECOG_CONCERN_COLUMN))
        )

        if result.concern is not None:
            result.lines.insert(
                0,
                f"{ECOG_CONCERN_TEXT}: {result.concern}",
            )

        return result

    def _build_cognitive_data(
        self,
        rid: str,
        cutoff: date,
        index_viscode: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        current: dict[str, Any] = {}
        current_provenance: dict[str, Any] = {}
        days_before_index: dict[str, int] = {}
        index_row_offsets: dict[str, int] = {}
        selected_visits: set[tuple[str, str]] = set()
        prior_rows: list[SourceRow] = []

        for table_key in COGNITIVE_FIELDS:
            prior_rows.extend(
                source_row
                for source_row in self._eligible_rows(
                    table_key,
                    rid,
                    cutoff,
                )
                if self._row_date(source_row) < cutoff
            )
            selected, same_visit = self._select_index_cognitive(
                table_key,
                rid,
                cutoff,
                index_viscode,
            )

            if selected is None:
                continue

            values, provenance = self._map_cognitive(selected)
            selected_date = self._row_date(selected)
            actual_days = (cutoff - selected_date).days
            current.update(values)
            current_provenance.update(provenance)
            index_row_offsets[table_key] = actual_days
            days_before_index.update(
                {
                    name: 0 if same_visit else actual_days
                    for name in values
                }
            )
            selected_visits.add(
                (table_key, self._visit_group(selected))
            )

        if current:
            current["visit"] = INDEX_VISIT_LABEL
            current["index_date"] = cutoff.isoformat()
            current["days_before_index"] = days_before_index
            current["index_row_offsets"] = index_row_offsets
            current["provenance"] = current_provenance

        longitudinal = self._cognitive_longitudinal(
            prior_rows,
            selected_visits,
            cutoff,
        )
        return current, longitudinal

    def _visit_group(self, source_row: SourceRow) -> str:
        """Group rows by visit code, or by date when a row has no code."""

        return (
            visit_code(source_row.values)
            or self._row_date(source_row).isoformat()
        )

    def _prior_timing(
        self,
        row_date: date,
        cutoff: date,
    ) -> dict[str, int]:
        """Express a prior row's timing from its date."""

        days_before = (cutoff - row_date).days
        return {
            "months_before_index": round(days_before / DAYS_PER_MONTH),
            "days_before_index": days_before,
        }

    def _cognitive_longitudinal(
        self,
        rows: list[SourceRow],
        excluded: set[tuple[str, str]],
        cutoff: date,
    ) -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, list[SourceRow]]] = defaultdict(
            lambda: defaultdict(list)
        )

        for source_row in rows:
            group = self._visit_group(source_row)

            if (source_row.table_key, group) not in excluded:
                grouped[group][source_row.table_key].append(source_row)

        visits: list[dict[str, Any]] = []

        for group, table_rows in grouped.items():
            measures: dict[str, Any] = {}
            provenance: dict[str, Any] = {}
            dates: list[date] = []

            for table_key, candidates in table_rows.items():
                usable = [
                    source_row
                    for source_row in candidates
                    if self._map_cognitive(source_row)[0]
                ]
                selected = self._select_latest(
                    usable,
                    COGNITIVE_FIELDS[table_key].values(),
                )

                if selected is None:
                    continue

                values, field_provenance = self._map_cognitive(selected)
                measures.update(values)
                provenance.update(field_provenance)
                dates.append(self._row_date(selected))

            if measures:
                visits.append(
                    {
                        "visit": normalized_visit(group),
                        **self._prior_timing(max(dates), cutoff),
                        **measures,
                        "provenance": provenance,
                    }
                )

        visits.sort(key=lambda record: -record["days_before_index"])
        return visits

    def _mri_outlier_reference(self) -> MRIOutlierReference:
        """Compute outlier statistics once, over the whole UCSFFSX7 table.

        This reads the file directly rather than through ``_load_table``,
        because the reference covers all participants, not only the cohort.
        """

        if self._mri_reference is None:
            path = self.table_paths.get("freesurfer")
            self._mri_reference = MRIOutlierReference.from_rows(
                read_csv_rows(path) if path is not None else []
            )

        return self._mri_reference

    def _freesurfer_selection_key(
        self,
        source_row: SourceRow,
    ) -> tuple[Any, ...]:
        """Rank MRI rows: not failed, then not an outlier, then most recent."""

        status = source_row.values.get("STATUS", "").strip().lower()
        overall_qc = source_row.values.get(
            "OVERALLQC",
            "",
        ).strip().lower()
        status_rank = {"complete": 2, "partial": 1}.get(status, 0)
        qc_rank = {
            "pass": 3,
            "partial": 2,
            "fail": 0,
        }.get(overall_qc, 1 if not overall_qc else 0)
        regional_passes = sum(
            source_row.values.get(column, "").strip().lower()
            == "pass"
            for column in ("TEMPQC", "VENTQC", "HIPPOQC")
        )
        completeness = sum(
            not is_missing(source_row.values.get(column))
            for column, _ in FREESURFER_FIELDS.values()
        )
        run_date = parse_adni_date(source_row.values.get("RUNDATE"))
        image_uid = source_row.values.get("IMAGEUID", "").strip()

        return (
            overall_qc != "fail",
            not self._mri_outlier_reference().is_outlier(
                source_row.values
            ),
            self._row_date(source_row) or date.min,
            (
                visit_month(visit_code(source_row.values))
                if visit_month(visit_code(source_row.values)) is not None
                else -2
            ),
            status_rank,
            qc_rank,
            regional_passes,
            completeness,
            run_date or date.min,
            image_uid.zfill(24),
            -source_row.row_number,
        )

    def _select_freesurfer(
        self,
        rows: Iterable[SourceRow],
    ) -> SourceRow | None:
        candidates = list(rows)

        if not candidates:
            return None

        return max(candidates, key=self._freesurfer_selection_key)

    def _scan_acquisition(
        self,
        selected_scan: SourceRow | None,
        rid: str,
        cutoff: date,
    ) -> tuple[SourceRow | None, str | None]:
        """Find the selected scan's acquisition row and how it was matched.

        Matches by scan date, then by visit code. A row without a field
        strength can't supply one, so it is not a match. Returns (None, "none")
        when nothing matches, and (None, None) when there is no selected scan.
        """

        if selected_scan is None:
            return None, None

        scan_date = self._row_date(selected_scan)
        scan_code = visit_code(selected_scan.values)
        rows = [
            source_row
            for table_key in ("mrimeta", "mri3meta")
            for source_row in self._eligible_rows(table_key, rid, cutoff)
            if self._map_fields(source_row, MRI_ACQUISITION_FIELDS)[0]
        ]
        same_date = [
            source_row
            for source_row in rows
            if self._row_date(source_row) == scan_date
        ]

        if same_date:
            return (
                self._select_latest(
                    same_date,
                    MRI_ACQUISITION_FIELDS.values(),
                ),
                "date",
            )

        same_code = [
            source_row
            for source_row in rows
            if scan_code is not None
            and visit_code(source_row.values) == scan_code
        ]

        if same_code:
            return (
                min(
                    same_code,
                    key=lambda source_row: (
                        abs((self._row_date(source_row) - scan_date).days),
                        source_row.row_number,
                    ),
                ),
                "visit_code",
            )

        return None, "none"

    def selected_scan_acquisition_match(
        self,
        rid: str,
        cutoff: date,
    ) -> str | None:
        """Say how the selected scan's acquisition row was matched."""

        return self._scan_acquisition(
            self._selected_index_scan(rid, cutoff),
            rid,
            cutoff,
        )[1]

    @staticmethod
    def _scan_failed(source_row: SourceRow) -> bool:
        return source_row.values.get("OVERALLQC", "").strip().lower() == "fail"

    def _index_scan_candidates(
        self,
        rows: Iterable[SourceRow],
        cutoff: date,
    ) -> list[SourceRow]:
        """Scans that may be the index view: in the lookback, not failed."""

        return [
            source_row
            for source_row in self._within_lookback(rows, cutoff)
            if not self._scan_failed(source_row)
        ]

    def _selected_index_scan(
        self,
        rid: str,
        cutoff: date,
    ) -> SourceRow | None:
        return self._select_freesurfer(
            self._index_scan_candidates(
                self._eligible_rows("freesurfer", rid, cutoff),
                cutoff,
            )
        )

    def only_failed_scans_in_window(self, rid: str, cutoff: date) -> bool:
        """Whether the lookback has scans, all of which failed QC."""

        scans = self._index_view_rows("freesurfer", rid, cutoff)
        return bool(scans) and all(
            self._scan_failed(source_row)
            for source_row in scans
        )

    def mri_outlier_missing_counts(self) -> dict[str, Any]:
        """Count missing volumes among the scans in the outlier reference."""

        reference = self._mri_outlier_reference()
        return {
            "scans_in_reference": reference.scan_count,
            "missing_by_column": reference.missing_by_column,
        }

    def selected_scan_is_outlier(
        self,
        rid: str,
        cutoff: date,
    ) -> bool | None:
        """Return the selected index scan's flag, or None without a scan."""

        selected = self._selected_index_scan(rid, cutoff)

        if selected is None:
            return None

        return self._mri_outlier_reference().is_outlier(selected.values)

    def _map_freesurfer(
        self,
        source_row: SourceRow,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Map one FreeSurfer row with field-specific QC enforcement."""

        values: dict[str, Any] = {}
        provenance: dict[str, Any] = {}
        source_values: dict[str, str] = {}
        metadata: dict[str, dict[str, str]] = {}
        excluded: list[dict[str, Any]] = []
        overall_qc = source_row.values.get("OVERALLQC", "").strip()
        overall_failed = overall_qc.lower() == "fail"

        for normalized_name, (
            source_column,
            qc_column,
        ) in FREESURFER_FIELDS.items():
            raw_value = source_row.values.get(source_column, "").strip()

            if is_missing(raw_value):
                continue

            failed_qc_column = next(
                (
                    column
                    for column in (
                        qc_column,
                        *FREESURFER_ADDITIONAL_QC.get(normalized_name, ()),
                    )
                    if source_row.values.get(
                        column,
                        "",
                    ).strip().lower() == "fail"
                ),
                None,
            )

            if overall_failed or failed_qc_column is not None:
                excluded.append(
                    {
                        "field": normalized_name,
                        "source_column": source_column,
                        "qc_field": (
                            "OVERALLQC"
                            if overall_failed
                            else failed_qc_column
                        ),
                        "qc_raw_value": (
                            overall_qc
                            if overall_failed
                            else source_row.values.get(
                                failed_qc_column,
                                "",
                            ).strip()
                        ),
                    }
                )
                continue

            value = typed_value(raw_value)

            if not isinstance(value, (int, float)):
                continue

            values[normalized_name] = value
            source_values[source_column] = raw_value
            provenance[normalized_name] = self._provenance(
                source_row,
                source_column,
            )
            field_metadata = self.dictionary.metadata(
                "UCSFFSX7",
                source_column,
                source_row.values.get("PHASE"),
            )

            if field_metadata:
                metadata[normalized_name] = field_metadata

        for derived_name, component_names in (
            FREESURFER_DERIVED_FIELDS.items()
        ):
            if not all(name in values for name in component_names):
                continue

            values[derived_name] = sum(
                values[name]
                for name in component_names
            )
            component_provenance = [
                provenance[name]
                for name in component_names
            ]
            provenance[derived_name] = {
                "source_table": source_row.source_table,
                "source_columns": [
                    item["source_column"]
                    for item in component_provenance
                ],
                "source_visit": visit_code(source_row.values),
                "source_date": self._row_date(source_row).isoformat(),
                "image_uid": typed_value(
                    source_row.values.get("IMAGEUID")
                ),
                "derivation": "sum of bilateral source measurements",
            }
            metadata[derived_name] = {
                "description": (
                    "Sum of the explicitly mapped left and right "
                    "dictionary-defined volumes."
                ),
                "units": "mm3",
            }

        processing_status = source_row.values.get("STATUS", "").strip()
        quality = {
            "processing_status_raw": processing_status or None,
            "overall_qc_raw": overall_qc or None,
            "temporal_qc_raw": (
                source_row.values.get("TEMPQC", "").strip() or None
            ),
            "ventricular_qc_raw": (
                source_row.values.get("VENTQC", "").strip() or None
            ),
            "hippocampal_qc_raw": (
                source_row.values.get("HIPPOQC", "").strip() or None
            ),
            "qc_finalized": processing_status.lower() == "complete",
        }

        values["freesurfer_version"] = (
            source_row.values.get("FSVER", "").strip() or None
        )
        values["image_uid"] = typed_value(
            source_row.values.get("IMAGEUID")
        )
        values["qc"] = quality

        if source_values:
            values["source_values"] = source_values

        if metadata:
            values["measurement_metadata"] = metadata

        if excluded:
            values["excluded_measurements"] = excluded

        return values, provenance

    def _build_mri_data(
        self,
        rid: str,
        cutoff: date,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        acquisition_rows = [
            *self._eligible_rows("mrimeta", rid, cutoff),
            *self._eligible_rows("mri3meta", rid, cutoff),
        ]
        freesurfer_rows = self._eligible_rows(
            "freesurfer",
            rid,
            cutoff,
        )
        # A failed scan is never the index view, even if it is the only one.
        selected_freesurfer = self._select_freesurfer(
            self._index_scan_candidates(freesurfer_rows, cutoff)
        )
        selected_acquisition, _ = self._scan_acquisition(
            selected_freesurfer,
            rid,
            cutoff,
        )

        if selected_freesurfer is None:
            longitudinal = self._mri_longitudinal(
                acquisition_rows,
                freesurfer_rows,
                None,
                None,
                cutoff,
            )
            return {}, longitudinal

        result: dict[str, Any] = {
            "visit": INDEX_VISIT_LABEL,
            "index_date": cutoff.isoformat(),
        }
        result_provenance: dict[str, Any] = {}

        if selected_acquisition is not None:
            acquisition_values, acquisition_provenance = self._map_fields(
                selected_acquisition,
                MRI_ACQUISITION_FIELDS,
            )

            if acquisition_values:
                acquisition_date = self._row_date(selected_acquisition)
                result["acquisition_date"] = acquisition_date.isoformat()
                result["acquisition_metadata"] = acquisition_values
                result_provenance.update(
                    {
                        f"acquisition_metadata.{key}": value
                        for key, value in acquisition_provenance.items()
                    }
                )

        if selected_freesurfer is not None:
            morphometry, morphometry_provenance = self._map_freesurfer(
                selected_freesurfer
            )

            if morphometry:
                scan_date = self._row_date(selected_freesurfer)
                days_before = (cutoff - scan_date).days
                result["morphometry_date"] = scan_date.isoformat()
                result.update(morphometry)
                result["days_before_index"] = {
                    name: days_before
                    for name in self._morphometry_measures(morphometry)
                }
                result_provenance.update(morphometry_provenance)

        if result_provenance:
            result["provenance"] = result_provenance

        return result, self._mri_longitudinal(
            acquisition_rows,
            freesurfer_rows,
            selected_acquisition,
            selected_freesurfer,
            cutoff,
        )

    @staticmethod
    def _morphometry_measures(morphometry: dict[str, Any]) -> list[str]:
        """Name the volumes present in one mapped FreeSurfer row."""

        return [
            name
            for name in (*FREESURFER_FIELDS, *FREESURFER_DERIVED_FIELDS)
            if name in morphometry
        ]

    def _mri_longitudinal(
        self,
        acquisition_rows: list[SourceRow],
        freesurfer_rows: list[SourceRow],
        selected_acquisition: SourceRow | None,
        selected_freesurfer: SourceRow | None,
        cutoff: date,
    ) -> list[dict[str, Any]]:
        """Map MRI rows older than the index-view scan.

        A scan dated between the index-view scan and the index date, such as a
        newer flagged scan that was passed over, is not a prior visit.
        """

        longitudinal: list[dict[str, Any]] = []
        older_than = (
            self._row_date(selected_freesurfer)
            if selected_freesurfer is not None
            else cutoff
        )

        for source_row in acquisition_rows:
            row_date = self._row_date(source_row)

            if row_date >= older_than or (
                selected_acquisition is not None
                and self._same_visit_row(source_row, selected_acquisition)
            ):
                continue

            row_values, row_provenance = self._map_fields(
                source_row,
                MRI_ACQUISITION_FIELDS,
            )

            if row_values:
                longitudinal.append(
                    {
                        "visit": normalized_visit(
                            visit_code(source_row.values)
                        ),
                        **self._prior_timing(row_date, cutoff),
                        "acquisition_metadata": row_values,
                        "provenance": {
                            f"acquisition_metadata.{key}": value
                            for key, value in row_provenance.items()
                        },
                    }
                )

        # Lowest-ranked first, so the best scan wins within one month.
        for source_row in sorted(
            freesurfer_rows,
            key=self._freesurfer_selection_key,
        ):
            row_date = self._row_date(source_row)

            if row_date >= older_than:
                continue

            morphometry, morphometry_provenance = self._map_freesurfer(
                source_row
            )

            if self._morphometry_measures(morphometry):
                longitudinal.append(
                    {
                        "visit": normalized_visit(
                            visit_code(source_row.values)
                        ),
                        **self._prior_timing(row_date, cutoff),
                        **morphometry,
                        "provenance": morphometry_provenance,
                    }
                )

        longitudinal.sort(
            key=lambda record: -record["days_before_index"]
        )
        return longitudinal

    def _same_visit_row(
        self,
        source_row: SourceRow,
        selected: SourceRow,
    ) -> bool:
        return (
            visit_code(source_row.values),
            self._row_date(source_row),
        ) == (
            visit_code(selected.values),
            self._row_date(selected),
        )

    @staticmethod
    def _csf_field_map(source_row: SourceRow) -> dict[str, str]:
        """Map verified Elecsys release aliases to canonical analytes."""

        aliases = {
            "abeta40": ("ABETA40", "AB40"),
            "abeta42": ("ABETA42", "ABETA"),
            "abeta42_abeta40_ratio": ("AB4240",),
            "total_tau": ("TAU",),
            "phosphorylated_tau": ("PTAU",),
            "batch": ("BATCH",),
        }
        field_map: dict[str, str] = {}

        for normalized_name, candidates in aliases.items():
            for source_column in candidates:
                if source_column in source_row.values:
                    field_map[normalized_name] = source_column
                    break

        return field_map

    def _build_biomarker_source(
        self,
        table_key: str,
        rid: str,
        cutoff: date,
        field_map_for: Callable[[SourceRow], dict[str, str]],
        selection_columns: tuple[str, ...],
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Build one source's index view and its prior-visit records.

        For amyloid and tau PET, rows whose QC flag is fail or cannot be
        processed are left out first (adni_agent/adni_adapter.py), for both.
        """

        rows = self._biomarker_candidates(table_key, rid, cutoff, field_map_for)
        selected = self._select_latest(
            self._within_lookback(rows, cutoff),
            selection_columns,
        )
        block: dict[str, Any] | None = None

        if selected is not None:
            field_map = field_map_for(selected)
            values, provenance = self._map_fields(selected, field_map)
            days_before = (cutoff - self._row_date(selected)).days
            days_before_index = {
                name: days_before
                for name in values
                if name not in BIOMARKER_CONTEXT_FIELDS
            }
            field_metadata = self._field_metadata(selected, field_map)
            source_values = {
                source_column: selected.values[source_column]
                for source_column in field_map.values()
                if not is_missing(selected.values.get(source_column))
            }

            if field_metadata:
                values["measurement_metadata"] = field_metadata

            if source_values:
                values["source_values"] = source_values

            if table_key == "csf":
                batch_meaning = self._decode_value(selected, "BATCH")

                if batch_meaning is not None:
                    values["batch_meaning"] = batch_meaning
            else:
                qc_raw = typed_value(selected.values.get("QC_FLAG"))

                if qc_raw is not None:
                    values["qc"] = {
                        "raw_value": qc_raw,
                        "meaning": (
                            self._decode_value(selected, "QC_FLAG")
                            or qc_meaning(qc_raw)
                        ),
                    }

            values["visit"] = INDEX_VISIT_LABEL
            values["index_date"] = cutoff.isoformat()
            values["days_before_index"] = days_before_index
            values["provenance"] = provenance
            block = values

        prior: list[dict[str, Any]] = []

        for source_row in rows:
            row_date = self._row_date(source_row)

            if row_date >= cutoff or (
                selected is not None
                and self._same_visit_row(source_row, selected)
            ):
                continue

            row_values, row_provenance = self._map_fields(
                source_row,
                field_map_for(source_row),
            )
            prior.append(
                {
                    "source": table_key,
                    "visit": normalized_visit(
                        visit_code(source_row.values)
                    ),
                    **self._prior_timing(row_date, cutoff),
                    **row_values,
                    "provenance": row_provenance,
                }
            )

        return block, prior

    def _has_measurement(
        self,
        source_row: SourceRow,
        field_map: dict[str, str],
    ) -> bool:
        return any(
            not is_missing(source_row.values.get(column))
            for name, column in field_map.items()
            if name not in BIOMARKER_CONTEXT_FIELDS
        )

    def _biomarker_candidates(
        self,
        table_key: str,
        rid: str,
        cutoff: date,
        field_map_for: Callable[[SourceRow], dict[str, str]],
        apply_qc: bool = True,
    ) -> list[SourceRow]:
        """Rows on or before the cutoff with a measurement; for PET, without
        rows whose QC flag excludes them unless apply_qc is False."""

        rows = [
            source_row
            for source_row in self._eligible_rows(table_key, rid, cutoff)
            if self._has_measurement(source_row, field_map_for(source_row))
        ]

        if apply_qc and table_key in qc_tables():
            rows = [
                source_row
                for source_row in rows
                if not qc_excluded(source_row.values.get(qc_column()))
            ]

        return rows

    def pet_qc_effects(
        self,
        rid: str,
        cutoff: date,
    ) -> dict[str, dict[str, Any]]:
        """What the PET QC rule changed, per PET source, for the build report.

        current: "no_scan" (no scan in the window either way), "unchanged",
        "changed" (an older passing scan is used) or "unavailable" (only
        excluded scans in the window). prior_values_dropped: excluded rows
        that would otherwise be prior visits with a value get_prior_visits
        shows.
        """

        effects: dict[str, dict[str, Any]] = {}
        specs = self._biomarker_specs()

        for table_key in sorted(qc_tables()):
            field_map_for, columns = specs[table_key]
            every = self._biomarker_candidates(table_key, rid, cutoff, field_map_for, apply_qc=False)
            kept = self._biomarker_candidates(table_key, rid, cutoff, field_map_for)
            before = self._select_latest(self._within_lookback(every, cutoff), columns)
            after = self._select_latest(self._within_lookback(kept, cutoff), columns)

            if before is None:
                current = "no_scan"
            elif after is None:
                current = "unavailable"
            elif after is before:
                current = "unchanged"
            else:
                current = "changed"

            shown = [
                key
                for key_source, key in BIOMARKER_SERIES.values()
                if key_source == table_key
            ]
            dropped = 0

            for source_row in every:
                if (
                    not qc_excluded(source_row.values.get(qc_column()))
                    or self._row_date(source_row) >= cutoff
                    or (before is not None and self._same_visit_row(source_row, before))
                ):
                    continue

                values, _ = self._map_fields(source_row, field_map_for(source_row))
                dropped += any(values.get(key) is not None for key in shown)

            effects[table_key] = {"current": current, "prior_values_dropped": dropped}

        return effects

    def _biomarker_specs(
        self,
    ) -> dict[str, tuple[Callable[[SourceRow], dict[str, str]], tuple[str, ...]]]:
        """Per biomarker source: its field map and its selection columns."""

        return {
            "csf": (
                self._csf_field_map,
                (
                    "ABETA40",
                    "ABETA42",
                    "AB40",
                    "ABETA",
                    "AB4240",
                    "TAU",
                    "PTAU",
                    "BATCH",
                ),
            ),
            "amyloid_pet": (
                lambda _: AMYLOID_PET_FIELDS,
                tuple(AMYLOID_PET_FIELDS.values()),
            ),
            "tau_pet": (
                lambda _: TAU_PET_FIELDS,
                tuple(TAU_PET_FIELDS.values()),
            ),
        }

    def _build_biomarkers(
        self,
        rid: str,
        cutoff: date,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        result: dict[str, Any] = {}
        longitudinal: list[dict[str, Any]] = []

        for table_key, (field_map_for, columns) in self._biomarker_specs().items():
            block, prior = self._build_biomarker_source(
                table_key,
                rid,
                cutoff,
                field_map_for,
                columns,
            )
            result[table_key] = block
            longitudinal.extend(prior)

        longitudinal.sort(
            key=lambda record: (
                -record["days_before_index"],
                record["source"],
            )
        )
        return result, longitudinal

    def _build_genetics(self, rid: str) -> dict[str, Any]:
        """Load the APOE genotype; it does not change, so undated rows count.

        Read by the L2C-FNN input builder; no agent tool reads it.
        """

        genotypes: dict[str, SourceRow] = {}

        for source_row in self._rows("apoe", rid):
            genotype = cohort_value(source_row.values, "GENOTYPE")

            if genotype is None:
                alleles = [
                    integer_code_text(source_row.values.get(column))
                    for column in ("APGEN1", "APGEN2")
                ]

                if all(
                    allele in APOE_ALLELES
                    for allele in alleles
                ):
                    genotype = "/".join(sorted(alleles))

            if genotype is not None:
                genotypes[genotype] = source_row

        if len(genotypes) != 1:
            return {}

        genotype, source_row = next(iter(genotypes.items()))
        return {
            "apoe_genotype": genotype,
            "provenance": {
                "apoe_genotype": {
                    "source_table": source_row.source_table,
                    "source_visit": visit_code(source_row.values),
                },
            },
        }

    @staticmethod
    def _diagnosis(source_row: SourceRow | None) -> str | None:
        if source_row is None:
            return None

        value = typed_value(source_row.values.get("DIAGNOSIS"))

        if value in (1, 1.0):
            return "CN"

        if value in (2, 2.0):
            return "MCI"

        if value in (3, 3.0):
            return "Dementia"

        return None

    @staticmethod
    def _cohort_diagnosis(value: Any) -> str | None:
        normalized = str(value or "").strip().lower()
        return {
            "cn": "CN",
            "mci": "MCI",
            "dementia": "Dementia",
        }.get(normalized)


# --- PET QC flags -------------------------------------------------------------------
# PET QC flags (amyloid and tau): code meanings and which rows are excluded.
#
# The codes come from config/pet_qc_flags.json, which cites the data
# dictionary's field description (its CODE column is empty for qc_flag). A row
# whose flag is an excluded code (fail, cannot be processed) is never selected,
# for the index view or as a prior visit. A row without a flag, or with another
# code, is kept.


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "pet_qc_flags.json"


@lru_cache(maxsize=1)
def pet_qc_config() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    unknown = set(config["excluded"]) - set(config["codes"])

    if unknown:
        raise ValueError(f"{CONFIG_PATH.name}: excluded codes {sorted(unknown)} are not in codes.")

    return config


def qc_tables() -> frozenset[str]:
    return frozenset(pet_qc_config()["tables"])


def qc_column() -> str:
    return pet_qc_config()["column"]


def qc_code(value: Any) -> str | None:
    """A flag cell as its code text ("2", "-2"), or None when empty."""

    text = re.sub(r"\.0+$", "", str(value if value is not None else "").strip())
    return text or None


def qc_meaning(value: Any) -> str | None:
    code = qc_code(value)
    return pet_qc_config()["codes"].get(code) if code is not None else None


def qc_excluded(value: Any) -> bool:
    """Whether a flag cell marks the row as failed or not processable."""

    return qc_code(value) in set(pet_qc_config()["excluded"])
