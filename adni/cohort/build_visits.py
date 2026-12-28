"""Build the per-visit and per-participant tables from loaded ADNI tables."""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

import adni_io
import config
import eligibility

log = logging.getLogger(__name__)

_H = config.FOLLOWUP_HORIZONS_MONTHS
SCANS_AFTER_INDEX_COLUMN = "_SCANS_AFTER_INDEX_SCAN"  # internal: the dates, for the selection report


def visit_columns() -> list[str]:
    """visits.csv column order."""
    measures = {t: [m.column for m in config.MEASURES if m.timing == t]
                for t in (config.SAME_VISIT, config.LOOKBACK, config.ON_OR_BEFORE)}
    return [
        "RID", "PHASE", "VISCODE", "VISIT_DATE", "MONTHS_SINCE_BASELINE", "AGE_AT_VISIT", "SEX",
        "EDUCATION", "DIAGNOSIS", "PREV_DIAGNOSIS", "CHANGED_SINCE_PREV",
        *measures[config.SAME_VISIT], *measures[config.LOOKBACK], config.INDEX_MRI_DATE_COLUMN,
        config.MRI_OUTLIER_COLUMN, config.MRI_OUTLIER_TRIGGERS_COLUMN,
        config.MRI_OUTLIER_ANY_COLUMN, config.MRI_OUTLIER_ANY_TRIGGERS_COLUMN,
        *measures[config.ON_OR_BEFORE],
        "N_PRIOR_DX_VISITS", "N_PRIOR_MMSE", "N_PRIOR_MRI", "N_EARLIER_VISITS_MMSE", "N_EARLIER_VISITS_MRI",
        "MONTHS_OF_PRIOR_HISTORY",
        "N_FUTURE_DX_VISITS", "LAST_FOLLOWUP_MONTHS", "N_FUTURE_MMSE", "N_FUTURE_MRI",
        *[f"DX_AT_{h}M" for h in _H], "CONVERTED_24M", "EVER_CHANGED_AFTER", "FIRST_CHANGE_MONTHS",
        eligibility.ELIGIBLE_COLUMN,
    ]


def participant_columns() -> list[str]:
    """participants.csv column order."""
    return [
        "RID", "PHASE_ENROLLED", "BASELINE_DIAGNOSIS", "N_DX_VISITS", "FOLLOWUP_YEARS",
        "DIAGNOSES_SEQUENCE", "EVER_CONVERTED", "EVER_REVERTED",
        eligibility.N_ELIGIBLE_COLUMN,
    ]


# ---------------------------------------------------------------------------
# Diagnosis visits
# ---------------------------------------------------------------------------


def resolve_diagnosis(dx: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Return (diagnosis label per row, counts) using the configured source order."""
    result = pd.Series([None] * len(dx), index=dx.index, dtype="object")
    blocked = pd.Series(False, index=dx.index)
    any_value = pd.Series(False, index=dx.index)
    sources: dict[str, int] = {}
    n_no_dx_code = 0
    for column, codes in config.DIAGNOSIS_SOURCES:
        if column not in dx.columns:
            continue
        values = pd.to_numeric(dx[column], errors="coerce")
        no_dx = values.isin(config.NO_DIAGNOSIS_CODES.get(column, set())) & result.isna() & ~blocked
        n_no_dx_code += int(no_dx.sum())
        blocked = blocked | no_dx
        any_value = any_value | dx[column].notna()
        mapped = values.map(codes)
        take = result.isna() & ~blocked & mapped.notna()
        sources[column] = int(take.sum())
        result = result.where(~take, mapped)
    unresolved = result.isna() & ~blocked
    counts = {
        "rows_by_source": sources,
        "rows_no_diagnosis_code": n_no_dx_code,
        "rows_unrecognised_code": int((unresolved & any_value).sum()),
        "rows_blank": int((unresolved & ~any_value).sum()),
    }
    return result, counts


def build_diagnosis_visits(table: adni_io.LoadedTable, quality: dict) -> pd.DataFrame:
    """One row per (RID, visit code) and per (RID, date), with a usable diagnosis."""
    full = pd.concat([table.df, table.missing_date_rows]) if len(table.missing_date_rows) else table.df
    labels, counts = resolve_diagnosis(full)
    log.info("Diagnosis rows by source: %s", counts["rows_by_source"])
    undated_dx = int(labels.loc[table.missing_date_rows.index].notna().sum())
    dx = table.df.assign(DIAGNOSIS=labels.loc[table.df.index])
    dx = dx.loc[dx["DIAGNOSIS"].notna()].copy()

    dx["_STAMP"] = adni_io.parse_dates(
        dx[config.UPDATE_STAMP_COLUMN] if config.UPDATE_STAMP_COLUMN in dx else pd.Series(None, index=dx.index, dtype="object")
    )
    dx["_IS_BL"] = dx["_VISCODE"].isin(config.BASELINE_VISCODES)
    n_before = len(dx)

    conflict_date = dx.groupby(["RID", "_DATE"])["DIAGNOSIS"].nunique()
    coded = dx.loc[dx["_VISCODE"].notna()]
    conflict_code = coded.groupby(["RID", "_VISCODE"])["DIAGNOSIS"].nunique()
    code_dates = coded.groupby(["RID", "_VISCODE"])["_DATE"].nunique()

    # Keep the latest-updated row per (RID, code), then one row per (RID, date),
    # preferring the baseline code so that a same-day sc/bl pair stays a baseline.
    dx = dx.sort_values(["RID", "_STAMP", "_DATE"], na_position="first", kind="stable")
    dx = pd.concat([
        dx.loc[dx["_VISCODE"].notna()].drop_duplicates(["RID", "_VISCODE"], keep="last"),
        dx.loc[dx["_VISCODE"].isna()],
    ])
    dx = dx.sort_values(["RID", "_IS_BL", "_STAMP"], na_position="first", kind="stable")
    dx = dx.drop_duplicates(["RID", "_DATE"], keep="last").sort_values(["RID", "_DATE"], kind="stable")

    quality["diagnosis"] = {
        **counts,
        "rows_without_date": undated_dx,
        "same_date_conflicts": int((conflict_date > 1).sum()),
        "same_visit_code_conflicts": int((conflict_code > 1).sum()),
        "same_visit_code_different_dates": int((code_dates > 1).sum()),
        "duplicate_rows_collapsed": n_before - len(dx),
        "visits_without_visit_code": int(dx["_VISCODE"].isna().sum()),
        "visits_with_other_visit_code": int(
            sum(adni_io.describe_viscode(c)[0] == "other" for c in dx["_VISCODE"].dropna())
        ),
    }
    return pd.DataFrame({
        "RID": dx["RID"].to_numpy(),
        "PHASE": dx[config.PHASE_COLUMN].to_numpy() if config.PHASE_COLUMN in dx else None,
        "VISCODE": dx["_VISCODE"].to_numpy(),
        "VISIT_DATE": dx["_DATE"].to_numpy(),
        "DIAGNOSIS": dx["DIAGNOSIS"].to_numpy(),
    })


def registry_baselines(table: adni_io.LoadedTable | None) -> pd.DataFrame:
    """Per RID, the earliest conducted baseline registry visit: RID, _DATE, PHASE."""
    empty = pd.DataFrame(columns=["RID", "_DATE", config.PHASE_COLUMN])
    if table is None:
        return empty
    reg = table.df.loc[table.df["_VISCODE"].isin(config.BASELINE_VISCODES)]
    not_done = pd.Series(False, index=reg.index)
    for column, codes in config.REGISTRY_NOT_DONE_ANY_PHASE.items():
        if column in reg:
            not_done |= pd.to_numeric(reg[column], errors="coerce").isin(codes)
    if config.PHASE_COLUMN in reg:
        for column, by_phase in config.REGISTRY_NOT_DONE_BY_PHASE.items():
            if column in reg:
                values = pd.to_numeric(reg[column], errors="coerce")
                for phase, codes in by_phase.items():
                    not_done |= (reg[config.PHASE_COLUMN] == phase) & values.isin(codes)
    reg = reg.loc[~not_done]
    if config.PHASE_COLUMN not in reg:
        reg = reg.assign(**{config.PHASE_COLUMN: None})
    return reg.sort_values("_DATE").drop_duplicates("RID")[["RID", "_DATE", config.PHASE_COLUMN]]


def add_baseline(visits: pd.DataFrame, registry: adni_io.LoadedTable | None, quality: dict) -> pd.DataFrame:
    """Add _BASELINE_DATE and _PHASE_ENROLLED: DXSUM bl, then REGISTRY bl, then first visit."""
    out = visits.copy()
    in_dx = (
        out.loc[out["VISCODE"].isin(config.BASELINE_VISCODES)]
        .sort_values("VISIT_DATE").drop_duplicates("RID").set_index("RID")
    )
    in_reg = registry_baselines(registry).set_index("RID")
    first = out.sort_values("VISIT_DATE").drop_duplicates("RID").set_index("RID")

    rids = pd.Index(first.index)
    from_dx = rids.isin(in_dx.index)
    from_reg = rids.isin(in_reg.index) & ~from_dx
    date = first["VISIT_DATE"].copy()
    phase = first["PHASE"].copy()
    date.loc[rids[from_reg]] = in_reg.loc[rids[from_reg], "_DATE"].to_numpy()
    phase.loc[rids[from_reg]] = in_reg.loc[rids[from_reg], config.PHASE_COLUMN].to_numpy()
    date.loc[rids[from_dx]] = in_dx.loc[rids[from_dx], "VISIT_DATE"].to_numpy()
    phase.loc[rids[from_dx]] = in_dx.loc[rids[from_dx], "PHASE"].to_numpy()

    out["_BASELINE_DATE"] = out["RID"].map(date).astype("datetime64[ns]")
    out["_PHASE_ENROLLED"] = out["RID"].map(phase)
    quality["baseline"] = {
        "participants_anchored_on_dxsum_bl": int(from_dx.sum()),
        "participants_anchored_on_registry_bl": int(from_reg.sum()),
        "participants_anchored_on_first_dx_visit": int((~from_dx & ~from_reg).sum()),
        "participants_without_bl_diagnosis": int((~from_dx).sum()),
    }
    return out


# ---------------------------------------------------------------------------
# Demographics
# ---------------------------------------------------------------------------


def _as_dates(series: pd.Series) -> pd.Series:
    """datetime64 Series; a map() that matched nothing returns floats, which this handles."""
    return pd.to_datetime(series).astype("datetime64[ns]")


def _first_valid_per_rid(df: pd.DataFrame, column: str, valid: pd.Series) -> pd.Series:
    subset = df.loc[valid & df[column].notna(), ["RID", column]]
    return subset.drop_duplicates("RID").set_index("RID")[column]


def add_demographics(visits: pd.DataFrame, table: adni_io.LoadedTable | None, quality: dict) -> pd.DataFrame:
    """Add SEX, EDUCATION and AGE_AT_VISIT. Each is static or derived per participant."""
    out = visits.copy()
    info = {"age_source": config.AGE_SOURCE_DESCRIPTION, "participants_age_from": {},
            "participants_without_age": 0, "participants_conflicting_sex": 0}
    if table is None:
        out["SEX"] = out["EDUCATION"] = out["AGE_AT_VISIT"] = np.nan
        info["age_source"] = "unavailable: PTDEMOG not found"
        quality["demographics"] = info
        return out

    demog = table.df.sort_values("_DATE", na_position="last", kind="stable")
    sex_code = (
        pd.to_numeric(demog[config.SEX_COLUMN], errors="coerce")
        if config.SEX_COLUMN in demog else pd.Series(np.nan, index=demog.index)
    )
    sex = sex_code.map(config.SEX_CODES)
    labelled = demog.assign(_SEX=sex)
    out["SEX"] = out["RID"].map(_first_valid_per_rid(labelled, "_SEX", sex.notna()))
    info["participants_conflicting_sex"] = int((labelled.groupby("RID")["_SEX"].nunique() > 1).sum())

    if config.EDUCATION_COLUMN in demog:
        years = pd.to_numeric(demog[config.EDUCATION_COLUMN], errors="coerce")
        low, high = config.EDUCATION_RANGE
        with_years = demog.assign(_EDU=years)
        out["EDUCATION"] = out["RID"].map(
            _first_valid_per_rid(with_years, "_EDU", years.between(low, high))
        )
    else:
        out["EDUCATION"] = np.nan

    baseline = out.drop_duplicates("RID").set_index("RID")["_BASELINE_DATE"]
    birth: dict[int, pd.Timestamp] = {}
    sources: dict[str, int] = {}
    dob_col = demog[config.DOB_COLUMN] if config.DOB_COLUMN in demog else pd.Series(None, index=demog.index, dtype="object")
    year_col = (
        demog[config.BIRTH_YEAR_COLUMN] if config.BIRTH_YEAR_COLUMN in demog
        else pd.Series(None, index=demog.index, dtype="object")
    )
    low, high = config.AGE_VALID_RANGE
    for rid, dob_text, year_text in zip(demog["RID"], dob_col, year_col):
        if rid in birth or rid not in baseline.index:
            continue
        dob, source = adni_io.parse_birth_date(dob_text, year_text)
        if dob is None:
            continue
        if dob > baseline[rid]:  # a two-digit year parsed into the wrong century
            dob = dob - pd.DateOffset(years=100)
        if low <= (baseline[rid] - dob).days / config.DAYS_PER_YEAR <= high:
            birth[rid] = dob
            sources[source] = sources.get(source, 0) + 1
    info["participants_age_from"] = sources

    dob_series = _as_dates(out["RID"].map(birth))
    baseline_age = (out["_BASELINE_DATE"] - dob_series).dt.days / config.DAYS_PER_YEAR
    since = (out["VISIT_DATE"] - out["_BASELINE_DATE"]).dt.days / config.DAYS_PER_YEAR
    out["AGE_AT_VISIT"] = (baseline_age + since).round(2)
    info["participants_without_age"] = int(out.loc[out["AGE_AT_VISIT"].isna(), "RID"].nunique())
    quality["demographics"] = info
    return out


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------


def _within(values: pd.Series, allowed: tuple | frozenset) -> pd.Series:
    return values.between(allowed[0], allowed[1]) if isinstance(allowed, tuple) else values.isin(allowed)


def _score_is_valid(df: pd.DataFrame, column: str) -> pd.Series:
    """Non-missing; if the column has ranges, also numeric and within its phase's range."""
    ranges = config.SCORE_VALID_VALUES.get(column)
    if ranges is None:
        return df[column].notna()
    values = pd.to_numeric(df[column], errors="coerce")
    valid = values.notna()
    if config.PHASE_COLUMN in df:
        for phase, allowed in ranges.items():
            valid &= (df[config.PHASE_COLUMN] != phase) | _within(values, allowed)
    return valid


def out_of_range_values(tables: dict[str, adni_io.LoadedTable]) -> dict[str, dict[str, int]]:
    """For each range-checked score column, the invalid values found and their row counts."""
    found: dict[str, dict[str, int]] = {}
    for table in tables.values():
        for column in config.SCORE_VALID_VALUES:
            if column in table.df:
                bad = table.df.loc[table.df[column].notna() & ~_score_is_valid(table.df, column), column]
                if len(bad):
                    found[column] = {str(v): int(n) for v, n in bad.value_counts().items()}
    return found


def accepted_outside_ranges(tables: dict[str, adni_io.LoadedTable]) -> dict[str, dict[str, dict[str, int]]]:
    """Valid values outside every range the column has, by phase then value.

    These pass only because their phase has no range in the dictionary, for example
    TRAASCOR above 150 outside ADNIGO.
    """
    found: dict[str, dict[str, dict[str, int]]] = {}
    for table in tables.values():
        for column, ranges in config.SCORE_VALID_VALUES.items():
            if column not in table.df:
                continue
            df = table.df
            values = pd.to_numeric(df[column], errors="coerce")
            in_a_range = pd.Series(False, index=df.index)
            for allowed in ranges.values():
                in_a_range |= _within(values, allowed)
            rows = df.loc[_score_is_valid(df, column) & ~in_a_range]
            if rows.empty:
                continue
            phases = rows[config.PHASE_COLUMN] if config.PHASE_COLUMN in rows else pd.Series(index=rows.index, dtype="object")
            counts = rows.groupby([phases.fillna("unknown phase"), column]).size()
            for (phase, value), n in counts.items():
                found.setdefault(column, {}).setdefault(str(phase), {})[str(value)] = int(n)
    return found


def _qc_key(value) -> str | None:
    """Canonical QC value: numbers compare numerically, text case-insensitively."""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    try:
        return f"{float(text):g}"
    except ValueError:
        return text


def _qualifying_rows(measure: config.Measure, key: str, table: adni_io.LoadedTable) -> pd.Series | None:
    """Boolean mask of the table's rows that satisfy a measure; None if it cannot be judged."""
    undated_allowed = config.TABLES[key].undated_ok
    if not table.has_date_column and not undated_allowed and measure.timing != config.SAME_VISIT:
        return None
    df = table.df
    keep = pd.Series(True, index=df.index)
    if measure.score_any_of:
        usable = [alt for alt in measure.score_any_of if all(c in df.columns for c in alt)]
        if not usable:
            return None
        keep = pd.Series(False, index=df.index)
        for alternative in usable:
            row_ok = pd.Series(True, index=df.index)
            for column in alternative:
                row_ok &= _score_is_valid(df, column)
            keep |= row_ok
    if measure.fail_column and measure.fail_column not in df.columns:
        log.warning("%s: %s has no %s column, so no rows are excluded", measure.column, key, measure.fail_column)
    elif measure.fail_column:
        qc = df[measure.fail_column].map(_qc_key)
        keep &= ~qc.isin({_qc_key(v) for v in measure.fail_values})
        if measure.column == config.MRI_MEASURE and not config.MRI_BLANK_QC_PASSES:
            keep &= qc.notna()
    if measure.timing != config.SAME_VISIT and not undated_allowed:
        keep &= df["_DATE"].notna()
    return keep


def robust_log_z(values: pd.Series, reference: pd.Series | None = None) -> pd.Series:
    """Robust z-score of log volumes against the reference (default: the values themselves).

    Blank for missing or non-positive values, or if the reference's MAD is 0.
    """
    def logs_of(volumes: pd.Series) -> pd.Series:
        return np.log(volumes.where(volumes > 0))

    reference_logs = logs_of(values if reference is None else reference)
    median = reference_logs.median()
    mad = (reference_logs - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return pd.Series(np.nan, index=values.index)
    return (logs_of(values) - median) / (config.MAD_TO_SD * mad)


def _missing_volume_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    """Rows with a missing code or blank in this column, and rows with other text that isn't a number."""
    missing = adni_io.clean_missing(frame[column]).isna()
    unreadable = adni_io.parse_volume(frame[column]).isna() & ~missing
    return {"missing": int(missing.sum()), "not_numeric": int(unreadable.sum())}


def _hippocampal_asymmetry(scans: pd.DataFrame) -> pd.Series:
    """|left - right| / mean(left, right). Blank unless both volumes are above zero."""
    left_column, right_column = config.MRI_ASYMMETRY_COLUMNS
    left, right = adni_io.parse_volume(scans[left_column]), adni_io.parse_volume(scans[right_column])
    return ((left - right).abs() / ((left + right) / 2)).where((left > 0) & (right > 0))


def _linear_percentile(values: pd.Series, fraction: float) -> float:
    """The adapter's percentile, written the same way so the limit is exactly the same number."""
    ordered = sorted(values.dropna())
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def mri_outlier_flags(scans: pd.DataFrame, reference: pd.DataFrame | None = None) -> tuple[pd.DataFrame | None, dict]:
    """Which rule each scan triggers, compared with the reference (default: the scans given).

    Returns (one boolean column per rule, statistics), or (None, {}) if no column is usable.
    """
    reference = scans if reference is None else reference
    columns = {c: label for c, label in config.MRI_OUTLIER_COLUMNS.items() if c in scans}
    if not columns:
        return None, {}
    triggers = pd.DataFrame(index=scans.index)
    by_structure = {}
    for column, label in columns.items():
        values = adni_io.parse_volume(scans[column])
        reference_values = adni_io.parse_volume(reference[column])
        z = robust_log_z(values, reference_values)
        hits = (z.abs() > config.MRI_OUTLIER_ROBUST_Z) | (values <= 0)
        triggers[label] = hits
        logs = np.log(reference_values.where(reference_values > 0))
        by_structure[column] = {
            "label": label,
            "median": None if logs.isna().all() else round(float(np.exp(logs.median())), 1),
            "mad_of_log": None if logs.isna().all() else round(float((logs - logs.median()).abs().median()), 4),
            "scans_flagged": int(hits.sum()),
        }
    asymmetry_stats = {"threshold": None, "scans_flagged": 0}
    if all(column in scans for column in config.MRI_ASYMMETRY_COLUMNS):
        reference_asymmetry = _hippocampal_asymmetry(reference)
        if reference_asymmetry.notna().any():
            threshold = _linear_percentile(reference_asymmetry, config.MRI_ASYMMETRY_PERCENTILE / 100)
            hits = _hippocampal_asymmetry(scans) > threshold
            triggers[config.MRI_ASYMMETRY_LABEL] = hits
            asymmetry_stats = {"threshold": round(float(threshold), 4), "scans_flagged": int(hits.sum())}
    return triggers, {"by_structure": by_structure, "hippocampal_asymmetry": asymmetry_stats}


def _flag_mri_outliers(table: adni_io.LoadedTable | None) -> tuple[pd.DataFrame | None, dict]:
    """Flag the table's dated, non-failed scans, always without using the exclusion option.

    As in the adapter, the reference is every non-failed row in the file, and volumes come from the raw text.
    Missing volumes can't trigger a flag and are left out of the reference.
    """
    if table is None:
        return None, {}
    measure = next(m for m in config.MEASURES if m.column == config.MRI_MEASURE)
    keep = _qualifying_rows(measure, "UCSFFSX7", table)
    if keep is None:
        return None, {}
    scans = table.df.loc[keep]
    raw = table.df if table.raw_rows is None else table.raw_rows
    failed = pd.Series(False, index=raw.index)
    if config.MRI_QC_COLUMN in raw:
        failed = raw[config.MRI_QC_COLUMN].map(_qc_key).isin({_qc_key(v) for v in config.MRI_QC_FAIL_VALUES})
    reference = raw.loc[~failed]
    checked = raw.loc[scans.index]
    triggers, reasons = mri_outlier_flags(checked, reference)
    if triggers is None:
        return None, {}
    missing_volumes = {
        column: {
            "label": label,
            "dated_scans": _missing_volume_counts(checked, column),
            "reference_rows": _missing_volume_counts(reference, column),
        }
        for column, label in config.MRI_OUTLIER_COLUMNS.items() if column in raw
    }
    flagged = triggers.any(axis=1)
    columns = {f"_TRIGGER:{label}": triggers[label] for label in triggers}
    info = {
        "eligible_scans": int(len(scans)), "reference_scans": int(len(reference)),
        "scans_flagged": int(flagged.sum()), "missing_volumes": missing_volumes, **reasons,
    }
    return scans.assign(_MRI_OUTLIER=flagged, **columns), info


def measure_events(measure: config.Measure, tables: dict[str, adni_io.LoadedTable]) -> pd.DataFrame | None:
    """Rows satisfying a measure as RID, _DATE, _VISCODE; None if the source is unavailable."""
    frames = []
    for key in measure.tables:
        table = tables.get(key)
        keep = None if table is None else _qualifying_rows(measure, key, table)
        if keep is not None:
            frames.append(table.df.loc[keep, ["RID", "_DATE", "_VISCODE"]])
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def recovered_undated_rows(
    measure: config.Measure, tables: dict[str, adni_io.LoadedTable], visits: pd.DataFrame
) -> dict[str, pd.Index]:
    """Per table, the undated qualifying rows whose visit code matches a diagnosis visit."""
    keys = visits[["RID", "VISCODE"]].dropna().rename(columns={"VISCODE": "_VISCODE"})
    recovered = {}
    for key in measure.tables:
        table = tables.get(key)
        keep = None if table is None else _qualifying_rows(measure, key, table)
        if keep is None:
            continue
        df = table.df
        undated = df.loc[keep & df["_DATE"].isna() & df["_VISCODE"].notna(), ["RID", "_VISCODE"]]
        matched = undated.assign(_ROW=undated.index).merge(keys, on=["RID", "_VISCODE"])
        recovered[key] = pd.Index(matched["_ROW"])
    return recovered


def _pairs(visits: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Every visit paired with every event of the same participant."""
    left = visits[["_VID", "RID", "VISIT_DATE", "VISCODE"]]
    return left.merge(events.rename(columns={"_VISCODE": "_EVENT_CODE"}), on="RID", how="inner")


def _flag(visits: pd.DataFrame, vids: pd.Series) -> pd.Series:
    return pd.Series(visits["_VID"].isin(set(vids)).to_numpy(), index=visits.index, dtype="boolean")


def _has_aliased_code(pairs: pd.DataFrame) -> pd.Series:
    """Rows whose visit code (sc) can count for the paired visit's code (bl), ignoring dates."""
    aliased = pd.Series(False, index=pairs.index)
    for code, others in config.VISIT_CODE_ALIASES.items():
        aliased |= (pairs["VISCODE"] == code) & pairs["_EVENT_CODE"].isin(others)
    return aliased


def _is_same_visit(pairs: pd.DataFrame, same_visit_days: int, sc_bl_max_days: int | None) -> pd.Series:
    """Same code, within the day window, or an sc row 0 to sc_bl_max_days before bl (None: never)."""
    days_before = (pairs["VISIT_DATE"] - pairs["_DATE"]).dt.days
    same = pairs["_EVENT_CODE"].notna() & (pairs["_EVENT_CODE"] == pairs["VISCODE"])
    same |= days_before.abs() <= same_visit_days
    if sc_bl_max_days is not None:
        same |= _has_aliased_code(pairs) & days_before.between(0, sc_bl_max_days)
    return same


def flag_same_visit(
    visits: pd.DataFrame, events: pd.DataFrame, same_visit_days: int,
    sc_bl_max_days: int | None = config.SC_BL_MAX_DAYS_DEFAULT,
) -> pd.Series:
    """Same visit code, within same_visit_days, or sc just before bl. Undated rows match on code only."""
    pairs = _pairs(visits, events)
    return _flag(visits, pairs.loc[_is_same_visit(pairs, same_visit_days, sc_bl_max_days), "_VID"])


def _sc_losses(visits: pd.DataFrame, events: pd.DataFrame, sc_bl_max_days: int) -> dict[str, int]:
    """Why these visits' sc rows don't count: too old, dated after bl, or undated."""
    pairs = _pairs(visits, events)
    pairs = pairs.loc[_has_aliased_code(pairs)]
    days_before = (pairs["VISIT_DATE"] - pairs["_DATE"]).dt.days
    by_visit = pd.DataFrame({
        "_VID": pairs["_VID"], "old": days_before > sc_bl_max_days, "after": days_before < 0, "undated": days_before.isna(),
    }).groupby("_VID").any()
    old = by_visit["old"]
    after = by_visit["after"] & ~old
    return {
        "over_the_cap": int(old.sum()),
        "sc_dated_after_bl": int(after.sum()),
        "sc_undated": int((by_visit["undated"] & ~old & ~after).sum()),
    }


def _sc_gaps(visits: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Days from the closest aliased (sc) event to each visit; positive means sc came first."""
    pairs = _pairs(visits, events)
    codes = {other for others in config.VISIT_CODE_ALIASES.values() for other in others}
    pairs = pairs.loc[pairs["_EVENT_CODE"].isin(codes) & pairs["_DATE"].notna()]
    gaps = (pairs["VISIT_DATE"] - pairs["_DATE"]).dt.days
    return gaps.loc[gaps.abs().groupby(pairs["_VID"]).idxmin()] if len(gaps) else gaps


def flag_lookback(visits: pd.DataFrame, events: pd.DataFrame, months: int) -> pd.Series:
    """Event dated from (visit minus months) up to and including the visit date."""
    pairs = _pairs(visits, events)
    start = pairs["VISIT_DATE"] - pd.DateOffset(months=months)
    hit = (pairs["_DATE"] >= start) & (pairs["_DATE"] <= pairs["VISIT_DATE"])
    return _flag(visits, pairs.loc[hit, "_VID"])


def flag_on_or_before(visits: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Dated on or before the visit; undated rows (only kept where allowed) always count."""
    pairs = _pairs(visits, events)
    hit = pairs["_DATE"].isna() | (pairs["_DATE"] <= pairs["VISIT_DATE"])
    return _flag(visits, pairs.loc[hit, "_VID"])


def count_prior_future(
    visits: pd.DataFrame, events: pd.DataFrame, same_visit_days: int,
    sc_bl_max_days: int | None = config.SC_BL_MAX_DAYS_DEFAULT,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Distinct event dates at earlier and later visits, plus the earliest prior date.

    An event matched to the current visit (same code, or within same_visit_days) is
    not "earlier" or "later" even if its date differs slightly. Otherwise an MRI
    taken days before a visit would count as an earlier visit's data.
    """
    dated = events.loc[events["_DATE"].notna()]
    pairs = _pairs(visits, dated)
    other_visit = pairs.loc[~_is_same_visit(pairs, same_visit_days, sc_bl_max_days)]
    prior = other_visit.loc[other_visit["_DATE"] < other_visit["VISIT_DATE"]]
    future = other_visit.loc[other_visit["_DATE"] > other_visit["VISIT_DATE"]]
    def per_visit(values: pd.Series) -> pd.Series:
        return values.reindex(visits["_VID"].to_numpy()).set_axis(visits.index)

    n_prior = per_visit(prior.groupby("_VID")["_DATE"].nunique()).fillna(0).astype("Int64")
    n_future = per_visit(future.groupby("_VID")["_DATE"].nunique()).fillna(0).astype("Int64")
    earliest = _as_dates(per_visit(prior.groupby("_VID")["_DATE"].min()))
    return n_prior, n_future, earliest


def _visit_identity(codes: pd.Series, dates: pd.Series, baselines: pd.Series, sc_bl_max_days: int) -> pd.Series:
    """Which visit each row belongs to: screening MRI and sc just before baseline are bl; no code means its date."""
    identity = codes.astype("object").where(codes.notna(), dates.dt.strftime("%Y-%m-%d"))
    days_before_baseline = (baselines - dates).dt.days
    near_baseline = codes.isin(config.SCREENING_VISCODES) & days_before_baseline.between(0, sc_bl_max_days)
    return identity.mask(near_baseline | codes.isin(config.SCREENING_MRI_VISCODES), config.BASELINE_VISCODES[0])


def _flagged_scan_dates(scans: pd.DataFrame | None) -> pd.DataFrame | None:
    """RID and date of flagged scans. A date that also has an unflagged row isn't flagged, as that row is preferred."""
    if scans is None:
        return None
    all_flagged = scans.groupby(["RID", "_DATE"])["_MRI_OUTLIER"].all()
    return all_flagged.loc[all_flagged].reset_index()[["RID", "_DATE"]]


def _index_scan_dates(pairs: pd.DataFrame, lookback_months: int, flagged_scans: pd.DataFrame | None) -> pd.Series:
    """Per visit, the date of the scan the index view uses: the latest unflagged one in the lookback, else the latest."""
    in_lookback = pairs.loc[pairs["_DATE"] >= pairs["VISIT_DATE"] - pd.DateOffset(months=lookback_months)]
    latest = in_lookback.groupby("_VID")["_DATE"].max()
    if flagged_scans is None:
        return latest
    marked = in_lookback.merge(flagged_scans, on=["RID", "_DATE"], how="left", indicator=True)
    latest_unflagged = marked.loc[marked["_merge"] == "left_only"].groupby("_VID")["_DATE"].max()
    return latest_unflagged.reindex(latest.index).fillna(latest)


def _index_scan_pairs(visits: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Each visit paired with its dated events up to and including the visit date."""
    pairs = _pairs(visits, events.loc[events["_DATE"].notna()])
    return pairs.loc[pairs["_DATE"] <= pairs["VISIT_DATE"]]


def index_mri_dates(
    visits: pd.DataFrame, events: pd.DataFrame, lookback_months: int, flagged_scans: pd.DataFrame | None
) -> pd.Series:
    """The date of the scan each visit's index view uses, blank if there is none."""
    dates = _index_scan_dates(_index_scan_pairs(visits, events), lookback_months, flagged_scans)
    return _as_dates(dates.reindex(visits["_VID"].to_numpy()).set_axis(visits.index))


def scans_after_index_scan(
    visits: pd.DataFrame, events: pd.DataFrame, lookback_months: int, flagged_scans: pd.DataFrame | None
) -> pd.Series:
    """Per visit, the dates of scans after the index scan, up to and including the visit date."""
    pairs = _index_scan_pairs(visits, events)
    index_scan = _index_scan_dates(pairs, lookback_months, flagged_scans).reindex(pairs["_VID"].to_numpy())
    newer = pairs.loc[pairs["_DATE"].to_numpy() > index_scan.to_numpy()]
    dates = newer.groupby("_VID")["_DATE"].agg(lambda found: sorted(set(found)))
    return pd.Series([dates.get(vid, []) for vid in visits["_VID"]], index=visits.index, dtype="object")


def count_earlier_visits(
    visits: pd.DataFrame, events: pd.DataFrame, lookback_months: int, same_visit_days: int,
    sc_bl_max_days: int, skip_index_scan: bool = False, flagged_scans: pd.DataFrame | None = None,
) -> pd.Series:
    """Earlier visits with an event, separate from the visit itself. Screening and baseline count as one.

    Separate means a different visit once sc and screening MRI count as bl, and more than
    same_visit_days away. With skip_index_scan, the scan the index view uses doesn't count, nor
    does any other row with its date. It is chosen as in the agent adapter: events are already
    not failed, then not flagged, then most recent. Only scans older than it count, so a
    flagged scan it passes over doesn't. Without an index scan, any earlier scan can count.
    """
    pairs = _index_scan_pairs(visits, events)
    earlier = pairs["_DATE"] < pairs["VISIT_DATE"]
    if skip_index_scan:
        index_scan = _index_scan_dates(pairs, lookback_months, flagged_scans)
        index_scan = index_scan.reindex(pairs["_VID"].to_numpy())
        earlier &= index_scan.isna().to_numpy() | (pairs["_DATE"].to_numpy() < index_scan.to_numpy())
    pairs = pairs.loc[earlier]
    baselines = visits.set_index("_VID")["_BASELINE_DATE"].reindex(pairs["_VID"].to_numpy()).set_axis(pairs.index)
    event_visit = _visit_identity(pairs["_EVENT_CODE"], pairs["_DATE"], baselines, sc_bl_max_days)
    index_visit = _visit_identity(pairs["VISCODE"], pairs["VISIT_DATE"], baselines, sc_bl_max_days)
    days_apart = (pairs["VISIT_DATE"] - pairs["_DATE"]).dt.days
    separate = (event_visit != index_visit) & (days_apart > same_visit_days)
    counts = event_visit.loc[separate].groupby(pairs.loc[separate, "_VID"]).nunique()
    return counts.reindex(visits["_VID"].to_numpy()).set_axis(visits.index).fillna(0).astype("Int64")


def mri_visit_code_counts(table: adni_io.LoadedTable | None) -> dict:
    """UCSFFSX7 rows by visit code, listing the codes that aren't sc, bl or mNN. Every row with a RID counts."""
    if table is None:
        return {"available": False}
    rows = pd.concat([table.df, table.missing_date_rows]) if len(table.missing_date_rows) else table.df
    counts = rows["_VISCODE"].value_counts()
    other = {str(c): int(n) for c, n in counts.items() if adni_io.describe_viscode(c)[0] == "other"}
    return {
        "available": True,
        "scans": int(len(rows)),
        "blank_code": int(rows["_VISCODE"].isna().sum()),
        "other_codes": other,
        "screening_mri_codes": list(config.SCREENING_MRI_VISCODES),
    }


def _na_flag(visits: pd.DataFrame) -> pd.Series:
    return pd.Series(pd.NA, index=visits.index, dtype="boolean")


def add_measures(
    visits: pd.DataFrame,
    tables: dict[str, adni_io.LoadedTable],
    lookback_months: int,
    same_visit_days: int,
    quality: dict,
    sc_bl_max_days: int = config.SC_BL_MAX_DAYS_DEFAULT,
) -> pd.DataFrame:
    """Add every HAS_* column and the prior/future test counts."""
    out = visits.copy()
    scans, outlier_info = _flag_mri_outliers(tables.get("UCSFFSX7"))
    events_by_measure: dict[str, pd.DataFrame | None] = {}
    unavailable: list[str] = []
    recovered_by_item: dict[str, dict[str, int]] = {}
    recovered_by_table: dict[str, set] = {}
    gained_through_sc: dict[str, int] = {}
    visits_gaining_through_sc: set = set()
    sc_gaps: list[pd.Series] = []
    lost_through_cap: dict[str, int] = {}
    visits_losing_through_cap: set = set()
    loss_reasons = {"over_the_cap": 0, "sc_dated_after_bl": 0, "sc_undated": 0}
    for measure in config.MEASURES:
        events = measure_events(measure, tables)
        events_by_measure[measure.column] = events
        if events is None:
            out[measure.column] = _na_flag(out)
            unavailable.append(measure.column)
            log.warning("%s is unavailable (source table or column not found)", measure.column)
        elif measure.timing == config.SAME_VISIT:
            out[measure.column] = flag_same_visit(out, events, same_visit_days, sc_bl_max_days)
            recovered = recovered_undated_rows(measure, tables, out)
            dated_only = flag_same_visit(out, events.loc[events["_DATE"].notna()], same_visit_days, sc_bl_max_days)
            recovered_by_item[measure.column] = {
                "rows_recovered": sum(len(rows) for rows in recovered.values()),
                "visits_gained": int((out[measure.column] & ~dated_only).sum()),
            }
            for key, rows in recovered.items():
                recovered_by_table.setdefault(key, set()).update(rows)
            without_sc = flag_same_visit(out, events, same_visit_days, None)
            gained = out.loc[(out[measure.column] & ~without_sc).astype(bool)]
            gained_through_sc[measure.column] = len(gained)
            visits_gaining_through_sc.update(gained["_VID"])
            sc_gaps.append(_sc_gaps(gained, events))
            pairs = _pairs(out, events)
            any_sc_code = _flag(out, pairs.loc[_has_aliased_code(pairs), "_VID"])
            lost = out.loc[((without_sc | any_sc_code) & ~out[measure.column]).astype(bool)]
            lost_through_cap[measure.column] = len(lost)
            visits_losing_through_cap.update(lost["_VID"])
            for reason, n in _sc_losses(lost, events, sc_bl_max_days).items():
                loss_reasons[reason] += n
        elif measure.timing == config.LOOKBACK:
            out[measure.column] = flag_lookback(out, events, lookback_months)
        else:
            out[measure.column] = flag_on_or_before(out, events)
    mri = events_by_measure.get(config.MRI_MEASURE)
    flagged_scans = _flagged_scan_dates(scans)
    if mri is None:
        index_dates = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    else:
        index_dates = index_mri_dates(out, mri, lookback_months, flagged_scans)
    out[config.INDEX_MRI_DATE_COLUMN] = index_dates

    def scans_after_index(events: pd.DataFrame | None) -> pd.Series:
        if events is None:
            return pd.Series([[] for _ in range(len(out))], index=out.index, dtype="object")
        return scans_after_index_scan(out, events, lookback_months, flagged_scans)

    out[SCANS_AFTER_INDEX_COLUMN] = scans_after_index(mri)
    if scans is None:
        out[config.MRI_OUTLIER_COLUMN] = _na_flag(out)
        out[config.MRI_OUTLIER_TRIGGERS_COLUMN] = None
        out[config.MRI_OUTLIER_ANY_COLUMN] = _na_flag(out)
        out[config.MRI_OUTLIER_ANY_TRIGGERS_COLUMN] = None
        unavailable.extend((config.MRI_OUTLIER_COLUMN, config.MRI_OUTLIER_ANY_COLUMN))
        quality["mri_outliers"] = {"available": False}
    else:
        def in_lookback(rows: pd.DataFrame) -> pd.Series:
            return flag_lookback(out, rows[["RID", "_DATE", "_VISCODE"]].drop_duplicates(), lookback_months)

        def at_index_scan(rows: pd.DataFrame) -> pd.Series:
            keys = set(zip(rows["RID"], rows["_DATE"]))
            return pd.Series([key in keys for key in zip(out["RID"], index_dates)], index=out.index, dtype="bool")

        out[config.MRI_OUTLIER_ANY_COLUMN] = in_lookback(scans.loc[scans["_MRI_OUTLIER"]])
        has_flagged = out[config.MRI_OUTLIER_ANY_COLUMN].astype(bool)
        has_clean = in_lookback(scans.loc[~scans["_MRI_OUTLIER"]]).astype(bool)
        index_flagged = at_index_scan(flagged_scans)
        out[config.MRI_OUTLIER_COLUMN] = index_flagged.astype("boolean").where(index_dates.notna(), pd.NA)
        labels = [c.split(":", 1)[1] for c in scans if c.startswith("_TRIGGER:")]
        triggered_any = pd.Series([[] for _ in range(len(out))], index=out.index, dtype="object")
        triggered_index = pd.Series([[] for _ in range(len(out))], index=out.index, dtype="object")
        for label in labels:
            rows = scans.loc[scans[f"_TRIGGER:{label}"]]
            hit_any = in_lookback(rows).astype(bool)
            hit_index = at_index_scan(rows) & index_flagged
            out[f"_MRI_TRIGGER:{label}"] = hit_index
            for row in out.index[hit_any]:
                triggered_any[row].append(label)
            for row in out.index[hit_index]:
                triggered_index[row].append(label)
        out[config.MRI_OUTLIER_ANY_TRIGGERS_COLUMN] = triggered_any.map(lambda found: "; ".join(found) or None)
        out[config.MRI_OUTLIER_TRIGGERS_COLUMN] = triggered_index.map(lambda found: "; ".join(found) or None)
        quality["mri_outliers"] = {
            "available": True,
            "robust_z_limit": config.MRI_OUTLIER_ROBUST_Z,
            "asymmetry_percentile": config.MRI_ASYMMETRY_PERCENTILE,
            **outlier_info,
            "visits_with_flagged_scan": int(has_flagged.sum()),
            "visits_with_flagged_index_scan": int(index_flagged.sum()),
            "visits_whose_only_scans_are_flagged": int((has_flagged & ~has_clean).sum()),
        }
    quality["unavailable_columns"] = unavailable
    quality["undated_recovery"] = {
        "by_item": recovered_by_item,
        "rows_by_table": {key: len(rows) for key, rows in recovered_by_table.items()},
    }
    gaps = pd.concat(sc_gaps) if sc_gaps else pd.Series(dtype="float64")
    quality["sc_for_bl"] = {
        "bl_visits": int(out["VISCODE"].isin(config.VISIT_CODE_ALIASES).sum()),
        "bl_visits_gaining_an_item": len(visits_gaining_through_sc),
        "by_item": gained_through_sc,
        "largest_gap_days": int(gaps.abs().max()) if len(gaps) else None,
        "max_days": sc_bl_max_days,
        "bl_visits_losing_an_item": len(visits_losing_through_cap),
        "lost_by_item": lost_through_cap,
        "item_losses_by_reason": loss_reasons,
    }

    def earlier_visits(events: pd.DataFrame | None, skip_index_scan: bool) -> pd.Series:
        if events is None:
            return pd.Series(pd.NA, index=out.index, dtype="Int64")
        return count_earlier_visits(
            out, events, lookback_months, same_visit_days, sc_bl_max_days, skip_index_scan, flagged_scans
        )

    out["N_EARLIER_VISITS_MMSE"] = earlier_visits(events_by_measure.get(config.MMSE_MEASURE), False)
    out["N_EARLIER_VISITS_MRI"] = earlier_visits(mri, True)

    first_dx = out.groupby("RID")["VISIT_DATE"].transform("min")
    earliest_dates = [first_dx.where(out["N_PRIOR_DX_VISITS"] > 0).rename("dx")]
    for name, measure_name in (("MMSE", config.MMSE_MEASURE), ("MRI", config.MRI_MEASURE)):
        events = events_by_measure.get(measure_name)
        if events is None:
            out[f"N_PRIOR_{name}"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
            out[f"N_FUTURE_{name}"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
            continue
        n_prior, n_future, earliest = count_prior_future(out, events, same_visit_days, sc_bl_max_days)
        out[f"N_PRIOR_{name}"] = n_prior
        out[f"N_FUTURE_{name}"] = n_future
        earliest_dates.append(earliest.rename(name))

    earliest_any = pd.concat(earliest_dates, axis=1).min(axis=1)
    history = (out["VISIT_DATE"] - earliest_any).dt.days / config.DAYS_PER_MONTH
    out["MONTHS_OF_PRIOR_HISTORY"] = history.fillna(0.0).round(2)

    quality["mri_qc"] = mri_qc_stats(out, tables.get("UCSFFSX7"))
    quality["pet_qc"] = {
        key: pet_qc_stats(tables.get(key)) for key in ("AMYLOID_PET", "TAU_PET")
    }
    return out


def mri_qc_stats(visits: pd.DataFrame, table: adni_io.LoadedTable | None) -> dict:
    """The raw QC values behind HAS_MRI_QC_PASS, and how many visits have such a scan."""
    if table is None:
        return {"available": False}

    def counts(column: str) -> dict[str, int]:
        if column not in table.df:
            return {}
        return {k: int(v) for k, v in table.df[column].map(_qc_key).fillna("blank").value_counts().items()}

    has_pass = visits[config.MRI_MEASURE].fillna(False).astype(bool)
    return {
        "available": True,
        "rows_by_overallqc": counts(config.MRI_QC_COLUMN),
        "blank_counts_as_pass": config.MRI_BLANK_QC_PASSES,
        "visits_with_mri_pass": int(has_pass.sum()),
    }


def pet_qc_stats(table: adni_io.LoadedTable | None) -> dict:
    if table is None or config.PET_QC_COLUMN not in table.df:
        return {"available": False}
    qc = table.df[config.PET_QC_COLUMN].map(_qc_key)
    return {
        "available": True,
        "rows_by_qc_flag": {k: int(v) for k, v in qc.fillna("blank").value_counts().items()},
        "rows_excluded_as_failed": int(qc.isin({_qc_key(v) for v in config.PET_QC_FAIL_VALUES}).sum()),
    }


# ---------------------------------------------------------------------------
# Longitudinal diagnosis columns
# ---------------------------------------------------------------------------


def add_diagnosis_history(visits: pd.DataFrame) -> pd.DataFrame:
    """Add previous-diagnosis, dx-visit count and baseline-relative columns."""
    out = visits.sort_values(["RID", "VISIT_DATE"], kind="stable").reset_index(drop=True)
    group = out.groupby("RID")
    out["PREV_DIAGNOSIS"] = group["DIAGNOSIS"].shift(1)
    out["CHANGED_SINCE_PREV"] = (out["PREV_DIAGNOSIS"] != out["DIAGNOSIS"]).astype("boolean").where(
        out["PREV_DIAGNOSIS"].notna(), pd.NA
    )
    out["N_PRIOR_DX_VISITS"] = group.cumcount().astype("Int64")
    out["N_FUTURE_DX_VISITS"] = (group["RID"].transform("size") - group.cumcount() - 1).astype("Int64")
    last = group["VISIT_DATE"].transform("max")
    out["_LAST_DX_DATE"] = last
    out["LAST_FOLLOWUP_MONTHS"] = ((last - out["VISIT_DATE"]).dt.days / config.DAYS_PER_MONTH).round(2)
    if "_BASELINE_DATE" in out:
        out["MONTHS_SINCE_BASELINE"] = (
            (out["VISIT_DATE"] - out["_BASELINE_DATE"]).dt.days / config.DAYS_PER_MONTH
        ).round(2)
    return out


def add_followup_diagnoses(visits: pd.DataFrame, tolerance_months: int) -> pd.DataFrame:
    """Add DX_AT_<h>M, EVER_CHANGED_AFTER and FIRST_CHANGE_MONTHS.

    DX_AT_<h>M is the later visit closest to (visit + h calendar months), within
    tolerance inclusive. On a tie, the earlier visit wins.
    """
    out = visits.copy()
    n = len(out)
    results = {h: np.full(n, None, dtype=object) for h in _H}
    bounds = {
        h: (
            (out["VISIT_DATE"] + pd.DateOffset(months=h)).to_numpy(),
            (out["VISIT_DATE"] + pd.DateOffset(months=h - tolerance_months)).to_numpy(),
            (out["VISIT_DATE"] + pd.DateOffset(months=h + tolerance_months)).to_numpy(),
        )
        for h in _H
    }
    ever = np.full(n, None, dtype=object)
    first_change = np.full(n, np.datetime64("NaT", "ns"))
    positions = out.groupby("RID").indices
    dates = out["VISIT_DATE"].to_numpy()
    labels = out["DIAGNOSIS"].to_numpy(dtype=object)
    for idx in positions.values():
        for offset, i in enumerate(idx):
            later = idx[offset + 1:]
            if len(later) == 0:
                continue
            changed = labels[later] != labels[i]
            ever[i] = bool(changed.any())
            if changed.any():
                first_change[i] = dates[later[np.argmax(changed)]]
            for h in _H:
                target, low, high = (b[i] for b in bounds[h])
                in_window = later[(dates[later] >= low) & (dates[later] <= high)]
                if len(in_window):
                    results[h][i] = labels[in_window[np.argmin(np.abs(dates[in_window] - target))]]
    for h in _H:
        out[f"DX_AT_{h}M"] = results[h]
    order = config.DIAGNOSIS_ORDER
    rank_at_24 = out["DX_AT_24M"].map(order)
    worse = (rank_at_24 > out["DIAGNOSIS"].map(order)).astype("boolean")
    out["CONVERTED_24M"] = worse.where(rank_at_24.notna(), pd.NA)
    out["EVER_CHANGED_AFTER"] = pd.array(ever, dtype="boolean")
    out["_FIRST_CHANGE_DATE"] = first_change
    out["FIRST_CHANGE_MONTHS"] = (
        (out["_FIRST_CHANGE_DATE"] - out["VISIT_DATE"]).dt.days / config.DAYS_PER_MONTH
    ).round(2)
    return out


# ---------------------------------------------------------------------------
# Participants
# ---------------------------------------------------------------------------


def build_participants(visits: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, group in visits.sort_values("VISIT_DATE", kind="stable").groupby("RID", sort=True):
        ranks = group["DIAGNOSIS"].map(config.DIAGNOSIS_ORDER).to_numpy()
        steps = np.diff(ranks)
        at_baseline = group.loc[group["VISCODE"].isin(config.BASELINE_VISCODES), "DIAGNOSIS"]
        baseline_dx = at_baseline.iloc[0] if len(at_baseline) else group["DIAGNOSIS"].iloc[0]
        baseline_date = group["_BASELINE_DATE"].iloc[0]
        followup = (group["VISIT_DATE"].iloc[-1] - baseline_date).days / config.DAYS_PER_YEAR
        rows.append({
            "RID": rid,
            "PHASE_ENROLLED": group["_PHASE_ENROLLED"].iloc[0],
            "BASELINE_DIAGNOSIS": baseline_dx,
            "N_DX_VISITS": len(group),
            "FOLLOWUP_YEARS": round(max(followup, 0.0), 2),
            "DIAGNOSES_SEQUENCE": ">".join(group["DIAGNOSIS"]),
            "EVER_CONVERTED": bool((steps > 0).any()),
            "EVER_REVERTED": bool((steps < 0).any()),
            eligibility.N_ELIGIBLE_COLUMN: int(group[eligibility.ELIGIBLE_COLUMN].sum()),
        })
    return pd.DataFrame(rows, columns=participant_columns())


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def build_tables(
    tables: dict[str, adni_io.LoadedTable],
    lookback_months: int = 12,
    same_visit_days: int = 30,
    followup_tolerance_months: int = 6,
    allowed_phases: tuple[str, ...] = config.ALLOWED_PHASES_DEFAULT,
    sc_bl_max_days: int = config.SC_BL_MAX_DAYS_DEFAULT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (visits, participants, quality counts) from loaded tables."""
    quality: dict = {"scores": {}}
    visits = build_diagnosis_visits(tables["DXSUM"], quality)
    visits = add_baseline(visits, tables.get("REGISTRY"), quality)
    visits = add_diagnosis_history(visits)
    visits["_VID"] = np.arange(len(visits))
    visits = add_demographics(visits, tables.get("PTDEMOG"), quality)
    visits = add_measures(visits, tables, lookback_months, same_visit_days, quality, sc_bl_max_days)
    visits = add_followup_diagnoses(visits, followup_tolerance_months)
    visits["_IN_ALLOWED_PHASE"] = visits["PHASE"].isin(allowed_phases)
    visits = eligibility.add_eligibility(visits)
    participants = build_participants(visits)

    quality["mri_visit_codes"] = mri_visit_code_counts(tables.get("UCSFFSX7"))
    quality["scores"]["out_of_range_values"] = out_of_range_values(tables)
    quality["scores"]["accepted_outside_ranges"] = accepted_outside_ranges(tables)
    quality["scores"]["missing_codes"] = {
        column: codes for table in tables.values() for column, codes in table.missing_codes.items()
    }

    moca = tables.get("MOCA")
    if moca is not None and "MOCA" in moca.df:
        quality["scores"]["moca_rows_with_total"] = int(moca.df["MOCA"].notna().sum())
        items = [c for c in config.MOCA_SCORED_ITEMS if c in moca.df]
        if len(items) == len(config.MOCA_SCORED_ITEMS):
            complete = moca.df[items].notna().all(axis=1)
            quality["scores"]["moca_rows_items_only"] = int((complete & moca.df["MOCA"].isna()).sum())
    apoe = tables.get("APOE")
    if apoe is not None:
        quality["scores"]["apoe_rows_undated_counted_at_every_visit"] = apoe.n_undated_kept
    quality["tables"] = {key: _table_quality(key, table, quality) for key, table in tables.items()}
    return visits, participants, quality


def _table_quality(key: str, table: adni_io.LoadedTable, quality: dict) -> dict:
    undated = table.n_missing_date + table.n_unparseable_date
    kept = undated if config.TABLES[key].undated_ok else quality["undated_recovery"]["rows_by_table"].get(key, 0)
    return {
        "rows": table.n_rows,
        "rows_missing_rid": table.n_missing_rid,
        "rows_missing_date": table.n_missing_date,
        "rows_unparseable_date": table.n_unparseable_date,
        "rows_dropped": table.n_missing_rid + undated - kept,
        "undated_rows_kept": kept,
    }


def visits_for_output(visits: pd.DataFrame) -> pd.DataFrame:
    return visits[visit_columns()].copy()
