"""Finding and reading ADNI tables: filenames, missing values, dates, visit codes."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import pandas as pd

import config

log = logging.getLogger(__name__)

_MISSING_UPPER = {v.upper() for v in config.MISSING_VALUES}
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
)}
_TIME_SUFFIX = re.compile(r"[ T]\d{1,2}:\d{2}.*$")
_PLAIN_NUMBER = re.compile(r"[+-]?\d+|[+-]?(?:\d+\.\d*|\.\d+)")

# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def filename_date(name: str) -> date | None:
    """Return the date embedded in a filename such as MMSE_10Oct2025.csv."""
    match = re.search(config.FILENAME_DATE_REGEX, name)
    if not match:
        return None
    month = _MONTHS.get(match.group(2).upper())
    if month is None:
        return None
    try:
        return date(int(match.group(3)), month, int(match.group(1)))
    except ValueError:
        return None


def _matches_prefix(stem: str, prefix: str) -> bool:
    # The separator check keeps MOCA from matching MOCAB, or FHQ from RECFHQ/FHQ2.
    return re.match(rf"{re.escape(prefix.upper())}(?:[_\-. ]|$)", stem.upper()) is not None


def find_table_file(data_dir: Path, table: config.Table) -> tuple[Path | None, list[Path]]:
    """Return (chosen file, all candidates) for the first prefix that has a file."""
    csvs = [
        p
        for p in Path(data_dir).rglob("*")
        if p.is_file()
        and p.suffix.lower() == ".csv"
        and not p.name.startswith(".")
        and not p.name.lower().endswith(config.DISCOVERY_EXCLUDE_SUFFIXES)
    ]
    for prefix in table.prefixes:
        candidates = [p for p in csvs if _matches_prefix(p.stem, prefix)]
        if candidates:
            def newest_first(p: Path):
                file_date = filename_date(p.name)
                return (file_date is not None, file_date or date.min, p.stat().st_mtime, p.name)

            return max(candidates, key=newest_first), candidates
    return None, []


# ---------------------------------------------------------------------------
# Cell-level cleaning
# ---------------------------------------------------------------------------


def clean_missing(
    series: pd.Series, extra_codes: tuple[float, ...] = (), missing_above: float | None = None
) -> pd.Series:
    """Strip whitespace and replace every configured missing value with NaN.

    extra_codes and missing_above are further numeric rules for this column only.
    """
    stripped = series.astype("object").where(series.notna(), None)
    stripped = stripped.map(lambda v: v.strip() if isinstance(v, str) else v)
    is_token = stripped.map(lambda v: v is None or (isinstance(v, str) and v.upper() in _MISSING_UPPER))
    numbers = pd.to_numeric(stripped, errors="coerce")
    is_number = numbers.isin((config.MISSING_NUMBER, *extra_codes))
    if missing_above is not None:
        is_number |= numbers > missing_above
    return stripped.mask(is_token | is_number).astype("object")


def parse_volume(series: pd.Series) -> pd.Series:
    """Volumes from raw text. Missing codes are blank, by the same rule as every other column.

    That includes any spelling of the missing number, such as -4.00 or -04. Text that isn't
    plainly an integer or decimal, such as 1e6, is also blank, as in the agent adapter.
    """
    def parse(value) -> float:
        text = "" if value is None or pd.isna(value) else str(value).strip()
        return float(text) if _PLAIN_NUMBER.fullmatch(text) else float("nan")

    return clean_missing(series).map(parse).astype("float64")


def _parse_one_date(value: str) -> datetime | None:
    text = _TIME_SUFFIX.sub("", value.strip())
    for fmt in config.DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        low, high = config.DATE_YEAR_RANGE
        return parsed if low <= parsed.year <= high else None
    return None


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse a column of date strings using the configured formats; bad values are NaT."""
    lookup = {v: _parse_one_date(v) for v in series.dropna().unique() if isinstance(v, str)}
    parsed = [lookup.get(v) if isinstance(v, str) else None for v in series]
    return pd.to_datetime(pd.Series(parsed, index=series.index, dtype="object"), errors="coerce").astype(
        "datetime64[ns]"
    )


def parse_birth_date(value, birth_year=None) -> tuple[pd.Timestamp | None, str | None]:
    """Return (date of birth, source) from PTDOB, falling back to PTDOBYY.

    Partial dates use the mid-month or mid-year day from config. A two-digit year
    can land in the future (01/15/45 parses as 2045); callers correct that using
    the baseline date.
    """
    if isinstance(value, str):
        full = _parse_one_date(value)
        if full is not None:
            return pd.Timestamp(full), config.DOB_COLUMN
        for fmt in config.DOB_PARTIAL_FORMATS:
            try:
                partial = datetime.strptime(value.strip(), fmt)
            except ValueError:
                continue
            if fmt == "%Y":
                month, day = config.DOB_MID_YEAR
                return pd.Timestamp(partial.year, month, day), config.DOB_COLUMN
            return pd.Timestamp(partial.year, partial.month, config.DOB_MID_MONTH_DAY), config.DOB_COLUMN
    if isinstance(birth_year, str):
        match = re.search(r"(?<!\d)(\d{4})(?!\d)", birth_year)
        if match:
            month, day = config.DOB_MID_YEAR
            return pd.Timestamp(int(match.group(1)), month, day), config.BIRTH_YEAR_COLUMN
    return None, None


# ---------------------------------------------------------------------------
# Visit codes
# ---------------------------------------------------------------------------


def normalize_viscode(value) -> str | None:
    """Lowercase a visit code and zero-pad month codes (m6 and m006 become m06)."""
    if not isinstance(value, str):
        return None
    code = value.strip().lower()
    if not code:
        return None
    month = re.fullmatch(r"m0*(\d+)", code)
    return f"m{int(month.group(1)):02d}" if month else code


def describe_viscode(code: str | None) -> tuple[str, int | None]:
    """Return (kind, month): sc is screening, bl is baseline, mNN is month NN."""
    if code in config.SCREENING_VISCODES:
        return "screening", None
    if code in config.BASELINE_VISCODES:
        return "baseline", 0
    month = re.fullmatch(r"m(\d+)", code or "")
    if month:
        return "month", int(month.group(1))
    return "other", None


def resolve_viscode(df: pd.DataFrame) -> pd.Series:
    """VISCODE2, falling back row by row to VISCODE, normalized."""
    result = pd.Series([None] * len(df), index=df.index, dtype="object")
    for column in config.VISCODE_COLUMNS:
        if column in df.columns:
            result = result.where(result.notna(), df[column].map(normalize_viscode))
    return result


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _clean_column(series: pd.Series) -> pd.Series:
    return clean_missing(
        series, config.SCORE_MISSING_CODES.get(series.name, ()), config.SCORE_MISSING_ABOVE.get(series.name)
    )


def missing_code_counts(series: pd.Series) -> dict[str, int]:
    """How often each raw value that clean_missing turns into NaN appears."""
    raw = series.map(lambda v: v.strip() if isinstance(v, str) else "")
    counts = raw[_clean_column(series).isna()].replace("", "blank").value_counts()
    return {str(value): int(n) for value, n in counts.items()}


def read_csv_raw(path: Path, columns: set[str] | None = None) -> pd.DataFrame:
    """Read a CSV as strings, with uppercased and stripped headers, values untouched."""
    def keep(name: str) -> bool:
        return columns is None or name.strip().upper() in columns

    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        usecols=keep,
        encoding="utf-8-sig",
        encoding_errors="replace",
        low_memory=False,
    )
    frame.columns = [c.strip().upper() for c in frame.columns]
    return frame.loc[:, ~frame.columns.duplicated()]


def read_csv_clean(path: Path, columns: set[str] | None = None) -> pd.DataFrame:
    """read_csv_raw, with every configured missing value replaced by NaN."""
    frame = read_csv_raw(path, columns)
    return frame.apply(_clean_column) if len(frame.columns) else frame


@dataclass
class LoadedTable:
    key: str
    path: Path
    df: pd.DataFrame  # columns include RID (int), _DATE, _VISCODE, plus the raw columns
    n_rows: int = 0
    n_missing_rid: int = 0
    n_missing_date: int = 0
    n_unparseable_date: int = 0
    n_undated_kept: int = 0
    has_date_column: bool = True
    missing_codes: dict[str, dict[str, int]] = field(default_factory=dict)
    missing_date_rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    # UCSFFSX7 only: every row as read, for the MRI outlier reference. Same index as df.
    raw_rows: pd.DataFrame | None = None


def columns_needed(key: str) -> set[str]:
    """The raw columns that the config can use from a table."""
    needed = {
        config.RID_COLUMN, config.PHASE_COLUMN, config.UPDATE_STAMP_COLUMN, *config.VISCODE_COLUMNS,
        *config.TABLES[key].date_columns,
    }
    for measure in config.MEASURES:
        if key in measure.tables:
            needed.update(c for alternative in measure.score_any_of for c in alternative)
            if measure.fail_column:
                needed.add(measure.fail_column)
    if key == "UCSFFSX7":
        needed.update(config.MRI_OUTLIER_COLUMNS)
    if key == "DXSUM":
        needed.update(column for column, _ in config.DIAGNOSIS_SOURCES)
    if key == "REGISTRY":
        needed.update(config.REGISTRY_NOT_DONE_ANY_PHASE)
        needed.update(config.REGISTRY_NOT_DONE_BY_PHASE)
    if key == "PTDEMOG":
        needed.update(
            {config.SEX_COLUMN, config.EDUCATION_COLUMN, config.DOB_COLUMN, config.BIRTH_YEAR_COLUMN}
        )
    return needed


def load_table(key: str, path: Path, keep_undated: bool | None = None) -> LoadedTable:
    """Read a table, then parse RID, date and visit code and drop unusable rows.

    Rows missing a date are dropped and counted, unless the table allows them or
    feeds an "at this visit" item (those rows can still match on visit code).
    keep_undated overrides this.
    """
    spec = config.TABLES[key]
    if keep_undated is None:
        keep_undated = spec.undated_ok or key in config.SAME_VISIT_TABLES
    untouched = read_csv_raw(path, columns_needed(key))
    missing_codes = {
        column: missing_code_counts(untouched[column])
        for column in config.SCORE_AUDIT_COLUMNS if column in untouched
    }
    raw = untouched.apply(_clean_column) if len(untouched.columns) else untouched
    n_rows = len(raw)

    rid = pd.to_numeric(raw[config.RID_COLUMN], errors="coerce") if config.RID_COLUMN in raw else None
    if rid is None:
        raise ValueError(f"{path.name}: no {config.RID_COLUMN} column")
    has_rid = rid.notna() & (rid == rid.round())
    frame = raw.loc[has_rid].copy()
    frame[config.RID_COLUMN] = rid[has_rid].astype("int64")

    date_text = pd.Series([None] * len(frame), index=frame.index, dtype="object")
    present = [c for c in spec.date_columns if c in frame.columns]
    for column in present:
        date_text = date_text.where(date_text.notna(), frame[column])
    frame["_DATE"] = parse_dates(date_text)
    frame["_VISCODE"] = resolve_viscode(frame)

    missing = date_text.isna()
    unparseable = date_text.notna() & frame["_DATE"].isna()
    loaded = LoadedTable(
        key=key,
        path=path,
        df=frame,
        n_rows=n_rows,
        n_missing_rid=int((~has_rid).sum()),
        n_missing_date=int(missing.sum()),
        n_unparseable_date=int(unparseable.sum()),
        has_date_column=bool(present),
        missing_codes=missing_codes,
        raw_rows=untouched if key == "UCSFFSX7" else None,
    )
    if keep_undated:
        loaded.n_undated_kept = int((missing | unparseable).sum())
    else:
        loaded.missing_date_rows = frame.loc[missing | unparseable]
        loaded.df = frame.loc[~(missing | unparseable)]
    return loaded


def load_all(data_dir: Path) -> tuple[dict[str, LoadedTable], dict]:
    """Discover and load every configured table. Missing tables warn and continue."""
    tables: dict[str, LoadedTable] = {}
    report = {"found": {}, "not_found": [], "warnings": []}
    for key, spec in config.TABLES.items():
        path, candidates = find_table_file(data_dir, spec)
        if path is None:
            report["not_found"].append(key)
            log.warning("Table %s not found (looked for prefixes: %s)", key, ", ".join(spec.prefixes))
            continue
        if len(candidates) > 1:
            message = f"{key}: {len(candidates)} files matched; using {path.name}"
            report["warnings"].append(message)
            log.info(message)
        try:
            tables[key] = load_table(key, path)
        except ValueError as error:
            report["not_found"].append(key)
            report["warnings"].append(f"{key}: not usable ({error})")
            log.warning("Table %s is not usable: %s", key, error)
            continue
        report["found"][key] = path.name
    return tables, report
