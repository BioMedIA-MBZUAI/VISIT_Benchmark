"""Build summary.json and summary.md. Counts only: no RIDs or row-level values."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd

import config
import eligibility


def _bool(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def spread(values: pd.Series) -> dict:
    values = values.dropna()
    if values.empty:
        return {"n": 0, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    return {
        "n": int(len(values)),
        "median": round(float(values.median()), 2),
        "q1": round(float(values.quantile(0.25)), 2),
        "q3": round(float(values.quantile(0.75)), 2),
        "min": round(float(values.min()), 2),
        "max": round(float(values.max()), 2),
    }


def item_availability(frame: pd.DataFrame, column: str) -> dict:
    if frame[column].isna().all():  # unavailable, or an empty group
        return {"pct": None, "status": "unavailable" if len(frame) else "no visits"}
    pct = round(100.0 * float(_bool(frame[column]).mean()), 1)
    return {"pct": pct, "status": "low" if pct < config.LOW_AVAILABILITY_PCT else "ok"}


def outlier_rates(frame: pd.DataFrame) -> dict:
    """How many of these visits' index scans are flagged, by which rule, and how many have any flagged scan."""
    flagged = frame[config.MRI_OUTLIER_COLUMN].fillna(False).astype(bool)
    any_flagged = frame[config.MRI_OUTLIER_ANY_COLUMN].fillna(False).astype(bool)

    def pct(part: int, whole: int) -> float | None:
        return round(100.0 * part / whole, 1) if whole else None

    visits, participants = len(frame), int(frame["RID"].nunique())
    flagged_visits, flagged_participants = int(flagged.sum()), int(frame.loc[flagged, "RID"].nunique())
    return {
        "visits": visits,
        "flagged_visits": flagged_visits,
        "pct_visits": pct(flagged_visits, visits),
        "participants": participants,
        "flagged_participants": flagged_participants,
        "pct_participants": pct(flagged_participants, participants),
        "any_flagged_scan_in_window_visits": int(any_flagged.sum()),
        "any_flagged_scan_in_window_participants": int(frame.loc[any_flagged, "RID"].nunique()),
        "by_measure": {
            c.rsplit(":", 1)[1]: int(frame[c].sum()) for c in frame if c.startswith("_MRI_TRIGGER:")
        },
    }


def disjoint_groups_feasible(participants_by_dx: dict[str, set], target: int) -> bool:
    """Can every diagnosis get `target` participants with nobody used twice?

    By Hall's theorem this holds exactly when every subset of diagnoses has at
    least target x |subset| participants between them.
    """
    groups = list(participants_by_dx)
    for size in range(1, len(groups) + 1):
        for subset in itertools.combinations(groups, size):
            union = set().union(*(participants_by_dx[g] for g in subset))
            if len(union) < target * size:
                return False
    return True


def _outcome_counts(eligible: pd.DataFrame) -> dict:
    """CHANGED_SINCE_PREV and CONVERTED_24M among eligible visits, per diagnosis."""
    def tally(frame: pd.DataFrame, column: str, blank_label: str) -> dict:
        values = frame[column]
        return {
            "true": int((values == True).sum()),  # noqa: E712
            "false": int((values == False).sum()),  # noqa: E712
            blank_label: int(values.isna().sum()),
            "participants_true": int(frame.loc[values.fillna(False).astype(bool), "RID"].nunique()),
        }

    groups = {dx: eligible.loc[eligible["DIAGNOSIS"] == dx] for dx in config.DIAGNOSES}
    return {
        dx: {
            "changed_since_prev": tally(frame, "CHANGED_SINCE_PREV", "no_previous_visit"),
            "converted_24m": tally(frame, "CONVERTED_24M", "no_24m_diagnosis"),
        }
        for dx, frame in groups.items()
    }


def _eligibility_summary(visits: pd.DataFrame) -> dict:
    """The visits that meet the index-visit rules."""
    eligible = visits.loc[visits[eligibility.ELIGIBLE_COLUMN]]
    per_dx_visits = {dx: int((eligible["DIAGNOSIS"] == dx).sum()) for dx in config.DIAGNOSES}
    people = {dx: set(eligible.loc[eligible["DIAGNOSIS"] == dx, "RID"]) for dx in config.DIAGNOSES}
    target = config.FEASIBILITY_TARGET_PER_DIAGNOSIS

    def changes(mask: pd.Series) -> dict:
        changed = eligible.loc[mask]
        return {
            "visits": int(len(changed)),
            "participants": int(changed["RID"].nunique()),
            "visits_per_diagnosis": {dx: int((changed["DIAGNOSIS"] == dx).sum()) for dx in config.DIAGNOSES},
        }

    change_counts = {"since_previous_visit": changes(_bool(eligible["CHANGED_SINCE_PREV"]))}
    for months in config.FOLLOWUP_HORIZONS_MONTHS:
        horizon = eligible["VISIT_DATE"] + pd.DateOffset(months=months)  # calendar months, as in DX_AT_<h>M
        change_counts[f"within_{months}_months_after"] = changes(eligible["_FIRST_CHANGE_DATE"] <= horizon)
        change_counts[f"followed_at_least_{months}_months"] = changes(eligible["_LAST_DX_DATE"] >= horizon)

    return {
        "outcomes": _outcome_counts(eligible),
        "mri_outliers": {
            "eligible": {dx: outlier_rates(eligible.loc[eligible["DIAGNOSIS"] == dx]) for dx in config.DIAGNOSES},
        },
        "description": eligibility.INDEX_VISIT_DESCRIPTION,
        "eligible_visits": int(len(eligible)),
        "eligible_participants": int(eligible["RID"].nunique()),
        "visits_per_diagnosis": per_dx_visits,
        "participants_per_diagnosis": {dx: len(people[dx]) for dx in config.DIAGNOSES},
        "funnel": eligibility.participant_funnel(visits),
        "diagnosis_changes": change_counts,
        "feasibility": {
            "target_per_diagnosis": target,
            "feasible": all(len(people[dx]) >= target for dx in config.DIAGNOSES),
            "feasible_with_distinct_participants": disjoint_groups_feasible(people, target),
        },
    }


def build_summary(
    visits: pd.DataFrame,
    participants: pd.DataFrame,
    quality: dict,
    table_report: dict,
    settings: dict,
) -> dict:
    """Assemble the summary dict from which both report files are written."""
    known = list(config.PHASE_ORDER)
    phases = sorted(
        visits["PHASE"].dropna().unique(),
        key=lambda p: (known.index(p) if p in known else len(known), p),
    )
    has_columns = [m.column for m in config.MEASURES]

    sorted_visits = visits.sort_values(["RID", "VISIT_DATE"], kind="stable")
    transitions = (
        sorted_visits.loc[sorted_visits["PREV_DIAGNOSIS"].notna()]
        .groupby(["PREV_DIAGNOSIS", "DIAGNOSIS"]).size()
    )

    followup = {
        dx: spread(participants.loc[participants["BASELINE_DIAGNOSIS"] == dx, "FOLLOWUP_YEARS"])
        for dx in config.DIAGNOSES
    }
    converted = participants["EVER_CONVERTED"].astype(bool)
    reverted = participants["EVER_REVERTED"].astype(bool)

    return {
        "settings": settings,
        "tables": {"found": table_report["found"], "not_found": table_report["not_found"]},
        "cohort": {
            "participants": int(visits["RID"].nunique()),
            "diagnosis_visits": int(len(visits)),
            "participants_per_phase": {p: int(visits.loc[visits["PHASE"] == p, "RID"].nunique()) for p in phases},
            "diagnosis_visits_per_phase": {p: int((visits["PHASE"] == p).sum()) for p in phases},
            "participants_enrolled_per_phase": {
                str(k): int(v) for k, v in participants["PHASE_ENROLLED"].value_counts().sort_index().items()
            },
            "participants_per_diagnosis": {
                dx: int(visits.loc[visits["DIAGNOSIS"] == dx, "RID"].nunique()) for dx in config.DIAGNOSES
            },
            "diagnosis_visits_per_diagnosis": {dx: int((visits["DIAGNOSIS"] == dx).sum()) for dx in config.DIAGNOSES},
        },
        "followup": {
            "years_per_baseline_diagnosis": followup,
            "diagnosis_visits_per_participant": spread(participants["N_DX_VISITS"].astype(float)),
        },
        "transitions": {
            "between_consecutive_visits": {f"{a}→{b}": int(n) for (a, b), n in transitions.items()},
            "participants_ever_converted": int(converted.sum()),
            "participants_ever_reverted": int(reverted.sum()),
            "participants_both": int((converted & reverted).sum()),
        },
        "availability": {
            "low_threshold_pct": config.LOW_AVAILABILITY_PCT,
            "overall": {c: item_availability(visits, c) for c in has_columns},
            "by_diagnosis": {
                dx: {c: item_availability(visits.loc[visits["DIAGNOSIS"] == dx], c) for c in has_columns}
                for dx in config.DIAGNOSES
            },
            "by_phase": {
                p: {c: item_availability(visits.loc[visits["PHASE"] == p], c) for c in has_columns} for p in phases
            },
        },
        "index_visit_rules": _eligibility_summary(visits),
        "mri_outliers_by_diagnosis": {
            dx: outlier_rates(visits.loc[visits["DIAGNOSIS"] == dx]) for dx in config.DIAGNOSES
        },
        "data_quality": quality,
        "warnings": table_report.get("warnings", []),
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def markdown_table(headers: list[str], rows: list[list]) -> list[str]:
    def cell(value) -> str:
        return "" if value is None else str(value)

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return lines + [""]


def _availability_cell(entry: dict) -> str:
    if entry["pct"] is None:
        return entry["status"]
    return f"{entry['pct']}%" + (" ⚠" if entry["status"] == "low" else "")


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _render_eligibility(rules: dict) -> list[str]:
    feasibility = rules["feasibility"]
    target = feasibility["target_per_diagnosis"]
    lines = [
        "## Index-visit rules",
        "",
        f"{rules['description']}.",
        "",
        f"Eligible: {rules['eligible_visits']} visits, {rules['eligible_participants']} participants.",
        "",
    ]
    lines += markdown_table(
        ["Diagnosis", "Eligible visits", "Eligible participants"],
        [[dx, n, rules["participants_per_diagnosis"][dx]] for dx, n in rules["visits_per_diagnosis"].items()],
    )
    lines += markdown_table(
        ["Requirement added", "Participants left", "Lost"],
        [[s["requirement"], s["participants"], s["lost"]] for s in rules["funnel"]],
    )
    labels = {
        "since_previous_visit": "Changed since previous visit",
        "within_24_months_after": "Changed within 24 months after",
        "within_36_months_after": "Changed within 36 months after",
        "followed_at_least_24_months": "Followed for at least 24 months (denominator)",
        "followed_at_least_36_months": "Followed for at least 36 months (denominator)",
    }
    lines += markdown_table(
        ["Among eligible visits", "Visits", "Participants", *config.DIAGNOSES],
        [
            [labels.get(key, key), c["visits"], c["participants"],
             *[c["visits_per_diagnosis"][dx] for dx in config.DIAGNOSES]]
            for key, c in rules["diagnosis_changes"].items()
        ],
    )
    lines += markdown_table(
        ["Diagnosis", "Changed since prev: true", "false", "No previous visit",
         "Converted by 24M: true", "false", "No 24-month diagnosis"],
        [
            [dx, o["changed_since_prev"]["true"], o["changed_since_prev"]["false"],
             o["changed_since_prev"]["no_previous_visit"], o["converted_24m"]["true"],
             o["converted_24m"]["false"], o["converted_24m"]["no_24m_diagnosis"]]
            for dx, o in rules["outcomes"].items()
        ],
    )
    outliers = rules["mri_outliers"]
    lines += [
        "Eligible visits whose index MRI is flagged: "
        + ", ".join(f"{dx}: {_rate_text(r)}" for dx, r in outliers["eligible"].items()) + ".",
        "",
    ]
    return lines + [
        f"{target} participants per diagnosis: feasible = {_yes_no(feasibility['feasible'])}; "
        f"with nobody counted in two groups = {_yes_no(feasibility['feasible_with_distinct_participants'])}.",
        "",
    ]


def _rate_text(rates: dict) -> str:
    return f"{rates['flagged_visits']} of {rates['visits']} ({rates['pct_visits']}%)"


def _render_mri_outliers(outliers: dict, by_diagnosis: dict) -> list[str]:
    if not outliers.get("available"):
        return ["- MRI outlier flag: unavailable"]
    asymmetry = outliers["hippocampal_asymmetry"]
    structures = ", ".join(f"{s['label']}: {s['scans_flagged']}" for s in outliers["by_structure"].values())
    return [
        "- MRI outliers (flagged but kept): "
        f"{outliers['scans_flagged']} of {outliers['eligible_scans']} dated non-failed scans, "
        f"against a reference of {outliers['reference_scans']} non-failed rows. "
        f"Robust z of log volume beyond {outliers['robust_z_limit']:g}: {structures}. "
        f"Hippocampal asymmetry above percentile {outliers['asymmetry_percentile']:g} "
        f"(threshold {asymmetry['threshold']}): {asymmetry['scans_flagged']}",
        "- All diagnosis visits whose index MRI is flagged: "
        + ", ".join(f"{dx}: {_rate_text(r)}" for dx, r in by_diagnosis.items())
        + f". Visits with any flagged scan in the lookback: {outliers['visits_with_flagged_scan']}. "
        f"Visits where every scan in the lookback is flagged: {outliers['visits_whose_only_scans_are_flagged']}",
        f"- Missing volumes, of {outliers['eligible_scans']} dated non-failed scans: "
        + ", ".join(f"{v['label']}: {v['dated_scans']['missing']}" for v in outliers["missing_volumes"].values())
        + f". Of {outliers['reference_scans']} reference rows: "
        + ", ".join(f"{v['label']}: {v['reference_rows']['missing']}" for v in outliers["missing_volumes"].values())
        + ". Not numeric, so also unused, in dated scans: "
        + ", ".join(f"{v['label']}: {v['dated_scans']['not_numeric']}" for v in outliers["missing_volumes"].values()),
    ]


def _render_score_audit(scores: dict) -> list[str]:
    """Every value of note in the audited score columns, and how it was handled."""
    rows = []
    for column in config.SCORE_AUDIT_COLUMNS:
        if column not in scores["missing_codes"]:
            rows.append([column, "table not found", "", ""])
            continue
        for value, n in scores["out_of_range_values"].get(column, {}).items():
            rows.append([column, f"`{value}`", n, "out of range, treated as missing"])
        accepted = scores["accepted_outside_ranges"].get(column, {})
        for phase, values in accepted.items():
            for value, n in values.items():
                rows.append([column, f"`{value}`", n, f"accepted: no range defined for {phase}"])
        for value, n in scores["missing_codes"][column].items():
            rows.append([column, f"`{value}`", n, "missing code"])
        if not (scores["out_of_range_values"].get(column) or accepted or scores["missing_codes"][column]):
            rows.append([column, "none found", 0, ""])
    return ["**Values outside the valid scores**", "", *markdown_table(["Column", "Value", "Rows", "Handling"], rows)]


def render_markdown(summary: dict) -> str:
    settings = summary["settings"]
    cohort = summary["cohort"]
    lines = [
        "# ADNI visit-analysis summary",
        "",
        "Counts only. Settings: "
        f"lookback {settings['lookback_months']} months, "
        f"same-visit window {settings['same_visit_days']} days, "
        f"follow-up tolerance {settings['followup_tolerance_months']} months, "
        f"index-visit phases {', '.join(settings['allowed_phases'])}, "
        f"`sc` counted for `bl` up to {settings['sc_bl_max_days']} days before, "
        "MRI outliers flagged but kept.",
        "",
        f"**{cohort['participants']} participants, {cohort['diagnosis_visits']} diagnosis visits.**",
        "",
        "## Participants and visits",
        "",
        "A participant is counted in every phase where they have a diagnosis visit.",
        "",
    ]
    lines += markdown_table(
        ["Phase", "Participants", "Diagnosis visits", "Enrolled in this phase"],
        [
            [p, n, cohort["diagnosis_visits_per_phase"][p], cohort["participants_enrolled_per_phase"].get(p, 0)]
            for p, n in cohort["participants_per_phase"].items()
        ],
    )
    lines += markdown_table(
        ["Diagnosis", "Participants", "Diagnosis visits"],
        [
            [dx, n, cohort["diagnosis_visits_per_diagnosis"][dx]]
            for dx, n in cohort["participants_per_diagnosis"].items()
        ],
    )

    followup = summary["followup"]
    lines += ["## Follow-up", ""]
    lines += markdown_table(
        ["Baseline diagnosis", "Participants", "Median years", "Q1", "Q3", "Max"],
        [
            [dx, s["n"], s["median"], s["q1"], s["q3"], s["max"]]
            for dx, s in followup["years_per_baseline_diagnosis"].items()
        ],
    )
    per_person = followup["diagnosis_visits_per_participant"]
    lines += [
        f"Diagnosis visits per participant: median {per_person['median']}, "
        f"IQR {per_person['q1']}–{per_person['q3']}, max {per_person['max']}.",
        "",
    ]

    transitions = summary["transitions"]
    lines += ["## Diagnosis transitions", ""]
    lines += markdown_table(
        ["Between consecutive visits", "Count"],
        [[k, v] for k, v in transitions["between_consecutive_visits"].items()],
    )
    lines += [
        f"Participants who ever converted: {transitions['participants_ever_converted']}. "
        f"Ever reverted: {transitions['participants_ever_reverted']}. "
        f"Both: {transitions['participants_both']}.",
        "",
    ]

    availability = summary["availability"]
    groups = [("All", availability["overall"])]
    groups += list(availability["by_diagnosis"].items()) + list(availability["by_phase"].items())
    lines += [
        "## Availability (% of diagnosis visits)",
        "",
        f"⚠ marks under {availability['low_threshold_pct']:.0f}%. Some tables only exist in certain "
        "phases, so a low figure can reflect study design rather than missing data.",
        "",
    ]
    lines += markdown_table(
        ["Item", *[name for name, _ in groups]],
        [
            [item, *[_availability_cell(values[item]) for _, values in groups]]
            for item in availability["overall"]
        ],
    )

    lines += _render_eligibility(summary["index_visit_rules"])

    quality = summary["data_quality"]
    diagnosis = quality["diagnosis"]
    baseline = quality["baseline"]
    demographics = quality["demographics"]
    lines += ["## Data quality", ""]
    lines += [
        "Tables not found: " + (", ".join(summary["tables"]["not_found"]) or "none") + ".",
        "",
        "Columns marked unavailable: " + (", ".join(quality["unavailable_columns"]) or "none") + ".",
        "",
    ]
    lines += markdown_table(
        ["Table", "File", "Rows", "No RID", "Missing date", "Unparseable date", "Rows dropped", "Undated rows used"],
        [
            [key, summary["tables"]["found"].get(key), t["rows"], t["rows_missing_rid"], t["rows_missing_date"],
             t["rows_unparseable_date"], t["rows_dropped"], t["undated_rows_kept"]]
            for key, t in quality["tables"].items()
        ],
    )
    recovery = quality["undated_recovery"]["by_item"]
    lines += [
        "**Undated rows recovered for \"at this visit\" items**",
        "",
        "Undated rows with a valid score whose visit code matches a diagnosis visit. They don't count towards "
        "prior or future counts. Visits gained had no dated match, so their flag depends on these rows.",
        "",
        *markdown_table(
            ["Item", "Rows recovered", "Visits gained"],
            [[item, r["rows_recovered"], r["visits_gained"]] for item, r in recovery.items()],
        ),
    ]
    sc = quality["sc_for_bl"]
    lines += [
        "**Screening data counted for baseline**",
        "",
        f"Baseline visits that gained an item only through `sc`: {sc['bl_visits_gaining_an_item']} of "
        f"{sc['bl_visits']}. Largest gap among these: {sc['largest_gap_days']} days.",
        "",
        f"Baseline visits that lost an item because of the {sc['max_days']}-day cap: "
        f"{sc['bl_visits_losing_an_item']}. Item losses by reason: `sc` too old: "
        f"{sc['item_losses_by_reason']['over_the_cap']}; `sc` dated after `bl`: "
        f"{sc['item_losses_by_reason']['sc_dated_after_bl']}; `sc` undated: "
        f"{sc['item_losses_by_reason']['sc_undated']}.",
        "",
        *markdown_table(
            ["Item", "Baseline visits gained", "Baseline visits lost to the cap"],
            [[k, v, sc["lost_by_item"][k]] for k, v in sc["by_item"].items()],
        ),
    ]
    sources = ", ".join(f"{k}: {v}" for k, v in diagnosis["rows_by_source"].items()) or "none"
    lines += [
        "**Diagnosis rows**",
        "",
        f"- Diagnosis taken from: {sources}",
        f"- Diagnosis rows without dates (dropped): {diagnosis['rows_without_date']}",
        f"- Conflicting diagnoses on the same date: {diagnosis['same_date_conflicts']}",
        f"- Conflicting diagnoses under one visit code: {diagnosis['same_visit_code_conflicts']}",
        f"- One visit code with different dates: {diagnosis['same_visit_code_different_dates']}",
        f"- Duplicate rows collapsed: {diagnosis['duplicate_rows_collapsed']}",
        f"- Rows with a no-diagnosis code such as TEAM_NODX (excluded): {diagnosis['rows_no_diagnosis_code']}",
        f"- Rows with an unrecognised diagnosis code (excluded): {diagnosis['rows_unrecognised_code']}",
        f"- Rows with a blank diagnosis (excluded): {diagnosis['rows_blank']}",
        f"- Visits with no visit code: {diagnosis['visits_without_visit_code']}",
        f"- Visits with a code other than sc, bl or mNN: {diagnosis['visits_with_other_visit_code']}",
        "",
        "**Baseline**",
        "",
        f"- Anchored on DXSUM bl: {baseline['participants_anchored_on_dxsum_bl']}; "
        f"on REGISTRY bl: {baseline['participants_anchored_on_registry_bl']}; "
        f"on first diagnosis visit: {baseline['participants_anchored_on_first_dx_visit']}",
        f"- Participants with no diagnosis at a bl visit: "
        f"{baseline['participants_without_bl_diagnosis']}",
        f"- Baseline age: {demographics['age_source']}. "
        f"Participants by source: {demographics['participants_age_from'] or 'none'}; "
        f"without an age: {demographics['participants_without_age']}",
        f"- Participants with conflicting sex codes: {demographics['participants_conflicting_sex']}",
        "",
        "**Scores and QC**",
        "",
    ]
    mri = quality["mri_qc"]
    if mri.get("available"):
        lines += [
            f"- UCSFFSX7 rows by OVERALLQC: {mri['rows_by_overallqc']}",
            f"- Visits with HAS_MRI_QC_PASS: {mri['visits_with_mri_pass']}",
        ]
    for key, pet in quality["pet_qc"].items():
        if pet.get("available"):
            lines.append(
                f"- {key} rows by qc_flag: {pet['rows_by_qc_flag']}; excluded as failed: {pet['rows_excluded_as_failed']}"
            )
    lines += _render_mri_outliers(quality["mri_outliers"], summary["mri_outliers_by_diagnosis"])
    scores = quality["scores"]
    lines.append(f"- Rows with a score outside its dictionary range, by value (treated as missing): "
                 f"{scores['out_of_range_values'] or 'none'}")
    lines.append(f"- Scores accepted only because their phase has no range, by phase and value: "
                 f"{scores['accepted_outside_ranges'] or 'none'}")
    if "moca_rows_with_total" in scores:
        lines.append(
            f"- MOCA rows with a total: {scores['moca_rows_with_total']}; "
            f"counted from complete items only: {scores.get('moca_rows_items_only', 0)}"
        )
    if "apoe_rows_undated_counted_at_every_visit" in scores:
        lines.append(
            f"- APOE rows with no test date, counted at every visit: "
            f"{scores['apoe_rows_undated_counted_at_every_visit']}"
        )
    lines.append("")
    lines += _render_score_audit(scores)
    if summary["warnings"]:
        lines += ["**Notes**", "", *[f"- {w}" for w in summary["warnings"]], ""]
    return "\n".join(lines)


def write_reports(summary: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
