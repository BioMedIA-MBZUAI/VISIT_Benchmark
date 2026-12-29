"""Everything ADNI-specific lives here: table prefixes, column names, codes.

Names were checked against DATADIC_29Oct2026.csv and the *_schema.csv files.
Column names are UPPERCASE because headers are uppercased on read
(so the dictionary's `qc_flag` is `QC_FLAG` and `EcogPtTotal` is `ECOGPTTOTAL`).
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

# Compared case-insensitively after stripping whitespace. Any value numerically
# equal to MISSING_NUMBER (-4, -4.0, -4.00) is also missing.
MISSING_VALUES = ("", "-4", "-4.0", "NA", "N/A", "NaN", "None", "NULL", "<NA>")
MISSING_NUMBER = -4.0

DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d-%b-%Y", "%Y/%m/%d")
# Dates outside this range are treated as unparseable.
DATE_YEAR_RANGE = (1900, 2100)

# The dictionary calls PTDOB a date, but a value can hold only a month and year,
# or only a year, so these are also tried.
DOB_PARTIAL_FORMATS = ("%m/%Y", "%Y-%m", "%m/%y", "%Y")

# Files to ignore during discovery, even when their name matches a prefix.
# Without this, MMSE_20Sep2026_schema.csv would be mistaken for the MMSE table.
DISCOVERY_EXCLUDE_SUFFIXES = ("_schema.csv",)

# Date in a filename, e.g. MMSE_20Sep2026.csv.
FILENAME_DATE_REGEX = r"_(\d{1,2})([A-Za-z]{3})(\d{4})(?![0-9])"

VISCODE_COLUMNS = ("VISCODE2", "VISCODE")  # first non-missing wins, row by row
RID_COLUMN = "RID"
PHASE_COLUMN = "PHASE"
UPDATE_STAMP_COLUMN = "UPDATE_STAMP"

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    prefixes: tuple[str, ...]  # tried in order; the first prefix with a file wins
    date_columns: tuple[str, ...] = ()  # first non-missing wins, row by row
    # True: rows without a date are kept instead of dropped.
    undated_ok: bool = False


# Never use USERDATE/USERDATE2 (the dictionary advises against them for comparing
# visits over time), RUNDATE/PROCESSDATE (processing dates), CMBGN/IHDTONSET
# (onset dates), or MOCA's DATE column (a scored orientation item).
TABLES: dict[str, Table] = {
    "DXSUM": Table(("DXSUM",), ("EXAMDATE",)),
    "REGISTRY": Table(("REGISTRY",), ("EXAMDATE",)),
    "PTDEMOG": Table(("PTDEMOG",), ("VISDATE", "EXAMDATE"), undated_ok=True),
    "MMSE": Table(("MMSE",), ("VISDATE", "EXAMDATE")),
    "MOCA": Table(("MOCA",), ("VISDATE", "EXAMDATE")),
    "CDR": Table(("CDR",), ("VISDATE", "EXAMDATE")),
    "ADAS": Table(("ADAS",), ("VISDATE", "EXAMDATE")),
    "FAQ": Table(("FAQ",), ("VISDATE", "EXAMDATE")),
    "NEUROBAT": Table(("NEUROBAT",), ("VISDATE", "EXAMDATE")),
    "ECOGPT": Table(("ECOGPT",), ("VISDATE", "COLDATE")),
    # Dictionary: ECOGPT covers ADNIGO/2/3 only; ADNI4 collects ECOG12PT instead.
    "ECOG12PT": Table(("ECOG12PT",), ("VISDATE", "COLDATE")),
    "MEDHIST": Table(("MEDHIST",), ("VISDATE", "EXAMDATE")),
    "FHQ": Table(("FHQ",), ("VISDATE", "EXAMDATE")),
    "FAMHXPAR": Table(("FAMHXPAR",), ("VISDATE", "EXAMDATE")),
    "FAMHXSIB": Table(("FAMHXSIB",), ("VISDATE", "EXAMDATE")),
    "INITHEALTH": Table(("INITHEALTH",), ("VISDATE", "EXAMDATE")),
    "RECCMEDS": Table(("RECCMEDS",), ("VISDATE", "EXAMDATE")),
    "UCSFFSX7": Table(("UCSFFSX7",), ("EXAMDATE",)),
    # The current table has the sample collection date in EXAMDATE; the
    # archived UPENNBIOMK10 uses DRAWDATE and UPENNBIOMK12_2020 uses EXAMDATE.
    "CSF": Table(
        ("UPENNBIOMK_ROCHE_ELECSYS", "UPENNBIOMK12_2020", "UPENNBIOMK10"),
        ("EXAMDATE", "DRAWDATE"),
    ),
    "AMYLOID_PET": Table(("UCBERKELEY_AMY_6MM",), ("SCANDATE",)),
    "TAU_PET": Table(("UCBERKELEY_TAU_6MM",), ("SCANDATE",)),
    # Dictionary: APTESTDT exists for ADNI1 only, so later phases have no test
    # date. A genotype does not change, so undated rows count at every visit.
    "APOE": Table(("APOERES",), ("APTESTDT",), undated_ok=True),
}

# ---------------------------------------------------------------------------
# Diagnosis
# ---------------------------------------------------------------------------

CN, MCI, DEMENTIA = "CN", "MCI", "Dementia"
DIAGNOSES = (CN, MCI, DEMENTIA)
DIAGNOSIS_ORDER = {CN: 1, MCI: 2, DEMENTIA: 3}  # up = conversion, down = reversion

# Tried in order, row by row. The current DXSUM holds only DIAGNOSIS; the older
# columns are kept for older exports, with the dictionary's mapping of their codes
# to DIAGNOSIS: DXCHANGE 1, 7, 9 are CN; 2, 4, 8 are MCI; 3, 5, 6 are Dementia.
DIAGNOSIS_SOURCES: tuple[tuple[str, dict[int, str]], ...] = (
    ("DIAGNOSIS", {1: CN, 2: MCI, 3: DEMENTIA}),
    ("DXCURREN", {1: CN, 2: MCI, 3: DEMENTIA}),
    (
        "DXCHANGE",
        {1: CN, 7: CN, 9: CN, 2: MCI, 4: MCI, 8: MCI, 3: DEMENTIA, 5: DEMENTIA, 6: DEMENTIA},
    ),
)
# DIAGNOSIS=10 (TEAM_NODX) marks TEAM rows that carry no formal diagnosis. These
# rows are excluded and never fall through to older columns.
NO_DIAGNOSIS_CODES = {"DIAGNOSIS": {10}}

# ---------------------------------------------------------------------------
# Visits and registry
# ---------------------------------------------------------------------------

BASELINE_VISCODES = ("bl",)
SCREENING_VISCODES = ("sc",)
# Screening and baseline are one visit (as in ADNIMERGE): for "at this visit" items, rows
# with these codes also count for the visit on the left, if dated from 0 to
# --sc-bl-max-days before it. They are then not "earlier" data for that visit. An older
# row is real earlier data; an undated one can't be shown to be in range, so it doesn't
# count. Only sc to bl: bl data doesn't count for sc.
VISIT_CODE_ALIASES = {"bl": ("sc",)}
SC_BL_MAX_DAYS_DEFAULT = 90
# Screening-MRI visit codes. They count as bl, at any date gap, when deciding whether an
# earlier visit is separate from the index visit (N_EARLIER_VISITS_*, the index-visit rules). The
# data dictionary doesn't list them. scmri is the translated code (VISCODE2) and v02 the raw ADNI2
# code for a new participant's screening MRI, both from ADNI's data forum and knowledge base. The selection
# report counts UCSFFSX7's other codes, so this list can be checked against the data.
SCREENING_MRI_VISCODES = ("scmri", "v02")
# By the index-visit rules, the index visit can't have one of these codes.
NOT_INDEX_VISCODES = (*BASELINE_VISCODES, *SCREENING_VISCODES, *SCREENING_MRI_VISCODES)
# Phases the index-visit rules allow (--phases).
ALLOWED_PHASES_DEFAULT = ("ADNIGO", "ADNI2", "ADNI3")

# Registry rows marked with these codes were not conducted, so they cannot anchor
# baseline. VISTYPE's "not done" code differs by phase.
REGISTRY_NOT_DONE_ANY_PHASE = {"RGCONDCT": {0}}
REGISTRY_NOT_DONE_BY_PHASE = {
    "VISTYPE": {"ADNIGO": {3}, "ADNI2": {3}, "ADNI3": {4}, "ADNI4": {4}, "TEAM": {4}},
}

# ---------------------------------------------------------------------------
# Demographics
# ---------------------------------------------------------------------------

SEX_COLUMN = "PTGENDER"
SEX_CODES = {1: "Male", 2: "Female"}
EDUCATION_COLUMN = "PTEDUCAT"
EDUCATION_RANGE = (0, 20)
DOB_COLUMN = "PTDOB"
BIRTH_YEAR_COLUMN = "PTDOBYY"
# PTDEMOG has no age column, so baseline age is computed from PTDOB, then PTDOBYY.
AGE_SOURCE_DESCRIPTION = (
    "computed: REGISTRY/DXSUM baseline date minus PTDEMOG.PTDOB (PTDEMOG.PTDOBYY if PTDOB is missing)"
)
AGE_VALID_RANGE = (18, 120)
DOB_MID_MONTH_DAY = 15  # day assumed when PTDOB has only month and year
DOB_MID_YEAR = (7, 1)  # month and day assumed when only the year is known

# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

_AV_TRIALS = ("AVTOT1", "AVTOT2", "AVTOT3", "AVTOT4", "AVTOT5")

# Dictionary ranges, only for the phases where the dictionary defines one. In any other
# phase, any numeric value is accepted. Invalid values count as missing and are reported.
# A tuple is an inclusive (low, high); a frozenset lists the allowed values.
_ADNI1_GO_2 = ("ADNI1", "ADNIGO", "ADNI2")


def _ranges(allowed: tuple | frozenset, *phases: str) -> dict[str, tuple | frozenset]:
    return {phase: allowed for phase in phases}


SCORE_VALID_VALUES: dict[str, dict[str, tuple | frozenset]] = {
    "MMSCORE": _ranges((0, 30), "ADNI1", "ADNI2", "ADNI3"),
    "MOCA": _ranges((0, 30), "ADNI3"),
    "CDGLOBAL": _ranges(frozenset({0.0, 0.5, 1.0, 2.0, 3.0}), "ADNI1", "ADNI3", "ADNI4", "TEAM"),
    "TOTSCORE": _ranges((0, 70), "ADNI3"),
    "TOTAL13": _ranges((0, 85), "ADNI3"),
    "FAQTOTAL": _ranges((0, 30), *_ADNI1_GO_2, "ADNI3"),
    **{c: _ranges((0, 15), *_ADNI1_GO_2) for c in _AV_TRIALS},
    "AVDEL30MIN": _ranges((0, 15), *_ADNI1_GO_2),
    "LIMMTOTAL": _ranges((0, 25), *_ADNI1_GO_2),
    "LDELTOTAL": _ranges((0, 25), *_ADNI1_GO_2),
    "CATANIMSC": _ranges((0, 77), *_ADNI1_GO_2),
    "TRAASCOR": _ranges((1, 150), "ADNIGO"),
    "TRABSCOR": _ranges((1, 300), "ADNIGO"),
    "BNTTOTAL": _ranges((0, 30), *_ADNI1_GO_2),
    "ANARTERR": _ranges((0, 50), *_ADNI1_GO_2),
    "CLOCKSCOR": _ranges((0, 5), *_ADNI1_GO_2),
    "COPYSCOR": _ranges((0, 5), *_ADNI1_GO_2),
    "ECOGPTTOTAL": _ranges((1, 4), "ADNI3"),
}


# Dictionary: the MOCA total exists for ADNI3/4 only. ADNIGO/2 rows have item
# scores only, so a complete set of scored items also counts. DATE here is the
# orientation item, not a date.
MOCA_SCORED_ITEMS = (
    "TRAILS", "CUBE", "CLOCKCON", "CLOCKNO", "CLOCKHAN", "LION", "RHINO", "CAMEL",
    "DIGFOR", "DIGBACK", "LETTERS", "SERIAL1", "SERIAL2", "SERIAL3", "SERIAL4", "SERIAL5",
    "REPEAT1", "REPEAT2", "FFLUENCY", "ABSTRAN", "ABSMEAS",
    "DELW1", "DELW2", "DELW3", "DELW4", "DELW5",
    "DATE", "MONTH", "YEAR", "DAY", "PLACE", "CITY",
)

# Dictionary: ECOGPTTOTAL exists for ADNI3 only; earlier phases have items only.
_ECOG_ITEMS = (
    *(f"MEMORY{i}" for i in range(1, 9)),
    *(f"LANG{i}" for i in range(1, 10)),
    *(f"VISSPAT{i}" for i in range(1, 9)),
    *(f"PLAN{i}" for i in range(1, 6)),
    *(f"ORGAN{i}" for i in range(1, 7)),
    *(f"DIVATT{i}" for i in range(1, 5)),
)
_ECOG12_ITEMS = tuple(f"ECOGPT{i}" for i in range(1, 13))


def _each(*columns: str) -> tuple[tuple[str, ...], ...]:
    """Score alternatives where any single column is enough."""
    return tuple((c,) for c in columns)


# ---------------------------------------------------------------------------
# Measures: one per HAS_* column
# ---------------------------------------------------------------------------

SAME_VISIT, LOOKBACK, ON_OR_BEFORE = "same_visit", "lookback", "on_or_before"


@dataclass(frozen=True)
class Measure:
    """How one HAS_* column is derived.

    score_any_of: a row qualifies if, for at least one inner tuple, every column
    is non-missing. Empty means the row existing is enough.
    fail_column/fail_values: rows with these values do not qualify.
    """

    column: str
    tables: tuple[str, ...]
    timing: str
    score_any_of: tuple[tuple[str, ...], ...] = ()
    fail_column: str | None = None
    fail_values: frozenset = frozenset()


# Lowercase comparison. A blank OVERALLQC counts as not failed. Set
# MRI_BLANK_QC_PASSES to False to require a rating.
MRI_QC_COLUMN = "OVERALLQC"
# As in the agent adapter, only "fail" (any case) counts as failed. The dictionary lists Pass/Fail/Partial
# for the older FreeSurfer tables and no codes for UCSFFSX7. The summary counts the values actually present.
MRI_QC_FAIL_VALUES = frozenset({"fail"})
MRI_BLANK_QC_PASSES = True
ICV_COLUMN = "ST10CV"

# Automated MRI outlier flag, the same rule as the agent adapter. Volumes use the same missing values as
# every other column, so -4.00 is missing. The adapter does the same, but it doesn't treat a
# leading-zero spelling such as -04 as missing; this does. The reference is every row in the file that hasn't
# failed QC, including undated rows and rows without a RID. Missing volumes can't trigger a flag and
# are left out of the reference. A scan is flagged
# if the robust z-score of a log volume here is beyond MRI_OUTLIER_ROBUST_Z, or if
# |left - right| / mean(left, right) for hippocampus is above MRI_ASYMMETRY_PERCENTILE.
# Robust z = (log volume - median) / (MAD_TO_SD * MAD). A volume of zero or below has no log,
# and can't be a real volume, so it is flagged too, and is left out of the asymmetry percentile.
MRI_OUTLIER_COLUMNS = {
    "ST29SV": "Left hippocampus volume",
    "ST88SV": "Right hippocampus volume",
    "ST24CV": "Left entorhinal volume",
    "ST83CV": "Right entorhinal volume",
    ICV_COLUMN: "Intracranial volume",
}
MRI_OUTLIER_ROBUST_Z = 4.0
MAD_TO_SD = 1.4826  # makes the MAD comparable with an SD for normally distributed values
MRI_ASYMMETRY_COLUMNS = ("ST29SV", "ST88SV")
MRI_ASYMMETRY_PERCENTILE = 99.5
MRI_ASYMMETRY_LABEL = "Hippocampal asymmetry"
INDEX_MRI_DATE_COLUMN = "INDEX_MRI_DATE"  # the scan the index view uses
MRI_OUTLIER_COLUMN = "HAS_MRI_OUTLIER"  # that scan is flagged; blank if there is no such scan
MRI_OUTLIER_TRIGGERS_COLUMN = "MRI_OUTLIER_TRIGGERS"  # which measures flagged that scan
MRI_OUTLIER_ANY_COLUMN = "ANY_MRI_OUTLIER_IN_WINDOW"  # any non-failed scan in the lookback is flagged
MRI_OUTLIER_ANY_TRIGGERS_COLUMN = "ANY_MRI_OUTLIER_TRIGGERS_IN_WINDOW"  # which measures flagged any of them

# qc_flag codes: 2 passed, 1 passed in part, 0 failed, -1 no assessment, -2 not
# processable. Empty this set to count every PET row that has a score.
PET_QC_COLUMN = "QC_FLAG"
PET_QC_FAIL_VALUES = frozenset({"0", "-2"})

MEASURES: tuple[Measure, ...] = (
    # At this visit: same visit code, or within --same-visit-days.
    Measure("HAS_MMSE", ("MMSE",), SAME_VISIT, _each("MMSCORE")),
    Measure("HAS_MOCA", ("MOCA",), SAME_VISIT, (("MOCA",), MOCA_SCORED_ITEMS)),
    Measure("HAS_CDR", ("CDR",), SAME_VISIT, _each("CDGLOBAL")),
    Measure("HAS_ADAS", ("ADAS",), SAME_VISIT, _each("TOTSCORE", "TOTAL13")),
    Measure("HAS_FAQ", ("FAQ",), SAME_VISIT, _each("FAQTOTAL")),
    # The dictionary marks RAVLT_IMMEDIATE as deprecated and points to the item
    # scores, so all five learning trials are required instead.
    Measure("HAS_RAVLT", ("NEUROBAT",), SAME_VISIT, (_AV_TRIALS,)),
    Measure("HAS_LOGICAL_MEMORY", ("NEUROBAT",), SAME_VISIT, _each("LDELTOTAL")),
    Measure(
        "HAS_NEUROBAT",
        ("NEUROBAT",),
        SAME_VISIT,
        (
            _AV_TRIALS,
            *_each(
                "AVDEL30MIN", "LDELTOTAL", "LIMMTOTAL", "CATANIMSC", "TRAASCOR", "TRABSCOR",
                "BNTTOTAL", "MINTTOTAL", "ANARTERR", "CLOCKSCOR", "COPYSCOR",
            ),
        ),
    ),
    Measure(
        "HAS_ECOG_PT",
        ("ECOGPT", "ECOG12PT"),
        SAME_VISIT,
        _each("ECOGPTTOTAL", *_ECOG_ITEMS, *_ECOG12_ITEMS),
    ),
    # Within --lookback-months before the visit (same day included).
    Measure(
        "HAS_MRI_QC_PASS",
        ("UCSFFSX7",),
        LOOKBACK,
        fail_column=MRI_QC_COLUMN,
        fail_values=MRI_QC_FAIL_VALUES,
    ),
    Measure("HAS_ICV", ("UCSFFSX7",), LOOKBACK, _each(ICV_COLUMN)),
    # CSF values can be strings such as ">1700", so these are presence checks only.
    Measure("HAS_CSF", ("CSF",), LOOKBACK, _each("ABETA42", "ABETA", "TAU", "PTAU")),
    Measure(
        "HAS_AMYLOID_PET",
        ("AMYLOID_PET",),
        LOOKBACK,
        _each("SUMMARY_SUVR", "CENTILOIDS"),
        PET_QC_COLUMN,
        PET_QC_FAIL_VALUES,
    ),
    Measure(
        "HAS_TAU_PET",
        ("TAU_PET",),
        LOOKBACK,
        _each("META_TEMPORAL_SUVR"),
        PET_QC_COLUMN,
        PET_QC_FAIL_VALUES,
    ),
    # Records on or before the visit.
    Measure("HAS_MEDHIST", ("MEDHIST",), ON_OR_BEFORE),
    Measure("HAS_FAMILY_HISTORY", ("FHQ", "FAMHXPAR", "FAMHXSIB"), ON_OR_BEFORE),
    Measure("HAS_INITHEALTH", ("INITHEALTH",), ON_OR_BEFORE),
    Measure("HAS_MEDICATIONS", ("RECCMEDS",), ON_OR_BEFORE),
    Measure("HAS_APOE", ("APOE",), ON_OR_BEFORE, (("GENOTYPE",), ("APGEN1", "APGEN2"))),
)

MMSE_MEASURE = "HAS_MMSE"  # drives N_PRIOR_MMSE / N_FUTURE_MMSE
MRI_MEASURE = "HAS_MRI_QC_PASS"  # drives N_PRIOR_MRI / N_FUTURE_MRI

# Tables behind an "at this visit" item keep undated rows, which can match on visit
# code alone. They never count towards date-based windows or prior/future counts.
SAME_VISIT_TABLES = frozenset(t for m in MEASURES if m.timing == SAME_VISIT for t in m.tables)

# Every cognitive score column: anything an "at this visit" item reads.
SCORE_COLUMNS = frozenset(
    c for m in MEASURES if m.timing == SAME_VISIT for alternative in m.score_any_of for c in alternative
)

# Missing codes beyond MISSING_VALUES, per column, in every phase. -1 is not in the global
# list because it is real elsewhere: in qc_flag, -1 means no assessment was made, and Centiloids
# can be negative. Trail Making also uses 0 and, for part B, 996.
SCORE_MISSING_CODES: dict[str, tuple[float, ...]] = {
    **{c: (-1.0,) for c in SCORE_COLUMNS},
    "TRAASCOR": (-1.0, 0.0),
    "TRABSCOR": (-1.0, 0.0, 996.0),
}

# Values above these are missing in every phase, whatever the dictionary range for the phase.
SCORE_MISSING_ABOVE: dict[str, float] = {"TRAASCOR": 150.0, "TRABSCOR": 300.0, "AVTOT5": 15.0}

# The summary lists the out-of-range values, values accepted only because the phase has
# no range, and raw missing codes for these columns.
SCORE_AUDIT_COLUMNS = ("MMSCORE", "FAQTOTAL", "CDGLOBAL", *_AV_TRIALS, "TRAASCOR", "TRABSCOR")

# ---------------------------------------------------------------------------
# Time and reporting
# ---------------------------------------------------------------------------

PHASE_ORDER = ("ADNI1", "ADNIGO", "ADNI2", "ADNI3", "ADNI4", "TEAM")  # order in reports
DAYS_PER_MONTH = 30.4375
DAYS_PER_YEAR = 365.25
FOLLOWUP_HORIZONS_MONTHS = (24, 36)  # DX_AT_24M, DX_AT_36M
LOW_AVAILABILITY_PCT = 50.0
FEASIBILITY_TARGET_PER_DIAGNOSIS = 20

# Cohort selection: order groups are filled in, and the group with a converter minimum.
SELECTION_GROUP_ORDER = (DEMENTIA, MCI, CN)
CONVERTER_MINIMUM_GROUP = MCI
MIN_CHANGED_DEFAULT = {DEMENTIA: 5, MCI: 5, CN: 0}  # --min-changed
FEMALE_LABEL = SEX_CODES[2]
MALE_LABEL = SEX_CODES[1]
