#!/usr/bin/env python3
"""Build normalized ADNI case and hidden-gold JSON files."""

from __future__ import annotations

import argparse
import json
import re
import sys
import statistics
from collections import Counter
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[1]),
    )

from adni_agent.adni_adapter import (
    ADNIDataAdapter,
    DEFAULT_LOOKBACK_MONTHS,
    ECOG_CONCERN_ANSWERS,
    ECOG_RATING_PHRASES,
    ECOG_STATUSES,
    EcogItems,
    SAME_VISIT_WINDOW_DAYS,
    HEALTH_PROBLEM_DROP_REASONS,
    CohortIndex,
    is_cognitive_drug,
    cohort_value,
    normalize_rid,
    normalized_cohort_row,
    read_csv_rows,
)
from adni_agent.mri_model import (
    THRESHOLD_CONFIG_PATH,
    DECISION_FALLBACK,
    DECISION_PRIMARY,
    DECISION_UNAVAILABLE,
    MRI_UNAVAILABLE_REASONS,
    VARIANTS,
    CollectedResults,
    attach_mri_model,
    load_threshold_config,
    mri_model_available,
    shown_score_disagrees,
)
from adni_agent.progression_model import (
    AVAILABLE as PROGRESSION_AVAILABLE,
    BUNDLE_RECORD_FILE,
    UNAVAILABLE_REASONS as PROGRESSION_UNAVAILABLE_REASONS,
    attach_progression_model,
)
from adni_agent.run_metadata import inside_repository
from adni_agent.schemas import AgentCase, GoldEvaluationData
from mri_model.download_lists import EXACT_METHODS, METHODS as MATCH_METHODS, SAME_SESSION_METHODS, TIE_STEPS


CASES_SUBDIRECTORY = "adni_cases"
GOLD_SUBDIRECTORY = "adni_gold"
REPORT_FILE_NAME = "build_report.json"

DIAGNOSIS_GROUPS = ("CN", "MCI", "Dementia")
NO_GOLD_DIAGNOSIS = "no_gold_diagnosis"

DATA_TYPE_AVAILABILITY = {
    "cognitive": "cognitive_assessments",
    "mri": "mri_features",
    "csf": "csf_biomarkers",
    "amyloid_pet": "amyloid_pet",
    "tau_pet": "tau_pet",
    "prior_visits": "longitudinal_data",
}


def diagnosis_comparison(gold: GoldEvaluationData) -> str:
    """Classify how the cohort diagnosis compares with DXSUM."""

    cohort = gold.gold_cognitive_state
    dxsum = gold.dxsum_diagnosis_at_index

    if cohort is None:
        return "cohort_diagnosis_missing_or_unrecognized"

    if dxsum is None:
        return "no_dxsum_on_or_before_index"

    return "match" if cohort == dxsum else "mismatch"


def mri_flag_comparison(gold: GoldEvaluationData) -> str:
    """Compare the selected scan's flag with the cohort's HAS_MRI_OUTLIER."""

    selected = gold.selected_mri_scan_flagged
    cohort = gold.has_mri_outlier

    if selected is None:
        return "no_selected_scan"

    if cohort is None:
        return "cohort_flag_missing"

    if selected == cohort:
        return "agree"

    return "selected_only" if selected else "cohort_only"


def index_scan_comparison(gold: GoldEvaluationData) -> str:
    """Compare the selected scan's date with the cohort's INDEX_MRI_DATE."""

    selected = gold.selected_mri_scan_date
    cohort = gold.index_mri_date

    if selected is None:
        return "no_selected_scan" if cohort else "no_scan_either"

    if cohort is None:
        return "cohort_date_missing"

    return "same" if selected == cohort else "different"


def index_scan_counts(golds: list[GoldEvaluationData]) -> dict[str, int]:
    """Count selected scans against the cohort's index scan, by date."""

    counts = Counter(index_scan_comparison(gold) for gold in golds)
    return {
        label: counts[label]
        for label in (
            "same",
            "different",
            "no_selected_scan",
            "cohort_date_missing",
            "no_scan_either",
        )
    }


def acquisition_match_counts(golds: list[GoldEvaluationData]) -> dict[str, int]:
    """Count how each selected scan's acquisition row was matched."""

    counts = Counter(gold.selected_mri_acquisition_match for gold in golds)
    return {
        "date": counts["date"],
        "visit_code": counts["visit_code"],
        "no_match": counts["none"],
        "no_selected_scan": counts[None],
    }


def cognitive_index_row_counts(cases: list[AgentCase]) -> dict[str, int]:
    """Count selected cognitive rows relative to the index date."""

    offsets = [
        offset
        for case in cases
        for offset in case.tool_data.cognitive_assessments.get(
            "index_row_offsets",
            {},
        ).values()
    ]
    return {
        "total": len(offsets),
        "dated_after_index": sum(offset < 0 for offset in offsets),
        "more_than_30_days_after_index": sum(
            offset < -SAME_VISIT_WINDOW_DAYS
            for offset in offsets
        ),
    }


def education_counts(cases: list[AgentCase]) -> dict[str, int]:
    """Cases whose patient has years of education, and cases without."""

    missing = sum(
        case.patient_visible.education_years is None for case in cases
    )
    return {"recorded": len(cases) - missing, "not_recorded": missing}


def diagnosis_group(gold: GoldEvaluationData) -> str:
    """Name the gold diagnosis group a case is reported under."""

    return gold.gold_cognitive_state or NO_GOLD_DIAGNOSIS


PET_QC_SOURCES = ("amyloid_pet", "tau_pet")


def _empty_pet_qc() -> dict:
    """Counts for the PET QC rule (adni_agent/adni_adapter.py), per PET source."""

    return {
        source: {
            # The current scan is an older passing one.
            "cases_current_scan_changed": 0,
            # Only excluded scans in the window: no current scan.
            "cases_current_scan_unavailable": 0,
            # Excluded rows that would otherwise be prior-visit values.
            "prior_visit_values_dropped": 0,
        }
        for source in PET_QC_SOURCES
    }


def add_pet_qc_counts(counts: dict, gold: GoldEvaluationData) -> None:
    for source, effect in gold.pet_qc_effects.items():
        pet = counts["pet_qc"].setdefault(source, _empty_pet_qc()[PET_QC_SOURCES[0]])
        pet["cases_current_scan_changed"] += effect.get("current") == "changed"
        pet["cases_current_scan_unavailable"] += effect.get("current") == "unavailable"
        pet["prior_visit_values_dropped"] += int(effect.get("prior_values_dropped") or 0)


def _empty_group() -> dict:
    return {
        "cases": 0,
        "with_kept_medication": 0,
        "data_available": dict.fromkeys(DATA_TYPE_AVAILABILITY, 0),
        "pet_qc": _empty_pet_qc(),
        "health_problems": {
            "cases_with_entries": 0,
            "median_entries_per_case": None,
            "max_entries_per_case": None,
            "cases_with_entries_from_both_sources": 0,
            "rows_dropped_by_reason": dict.fromkeys(
                HEALTH_PROBLEM_DROP_REASONS,
                0,
            ),
        },
        "ecog": {
            "cases_with_items": 0,
            # Rated items only, over all cases in the group; CONCERN is
            # counted separately below.
            "median_items_per_case": None,
            "max_items_per_case": None,
            "items_by_rating": dict.fromkeys(ECOG_RATING_PHRASES.values(), 0),
            "cases_by_concern": {
                **dict.fromkeys(ECOG_CONCERN_ANSWERS.values(), 0),
                "not_recorded": 0,
            },
            # "included", or why the list is empty.
            "cases_by_status": dict.fromkeys(ECOG_STATUSES, 0),
        },
    }


def add_ecog_counts(counts: dict, gold: GoldEvaluationData, ecog: EcogItems | None) -> None:
    """Add one case's ECog-Pt counts to its group."""

    ecog_counts = counts["ecog"]
    ecog_counts["cases_with_items"] += bool(gold.ecog_available)

    for rating, count in gold.ecog_rating_counts.items():
        ecog_counts["items_by_rating"][rating] = (
            ecog_counts["items_by_rating"].get(rating, 0) + count
        )

    if ecog is None:
        return

    ecog_counts["cases_by_status"][ecog.status] += 1

    if ecog.lines:
        ecog_counts["cases_by_concern"][ecog.concern or "not_recorded"] += 1


def diagnosis_group_counts(
    cases: list[AgentCase],
    golds: list[GoldEvaluationData],
    ecog: list[EcogItems] | None = None,
) -> dict[str, dict]:
    """Count cases with kept data, per gold diagnosis group."""

    groups = {group: _empty_group() for group in DIAGNOSIS_GROUPS}
    entries_per_case: dict[str, list[int]] = {
        group: [] for group in DIAGNOSIS_GROUPS
    }
    ecog_items_per_case: dict[str, list[int]] = {
        group: [] for group in DIAGNOSIS_GROUPS
    }
    ecog = ecog if ecog is not None else [None] * len(cases)

    for case, gold, case_ecog in zip(cases, golds, ecog):
        group = diagnosis_group(gold)
        counts = groups.setdefault(group, _empty_group())
        history = case.tool_data.clinical_history
        health = counts["health_problems"]
        entries = len(history.get("health_problems") or [])
        counts["cases"] += 1
        counts["with_kept_medication"] += bool(
            history.get("medication_records")
        )
        entries_per_case.setdefault(group, []).append(entries)
        health["cases_with_entries"] += entries > 0
        health["cases_with_entries_from_both_sources"] += (
            len(gold.health_problems_kept_by_source) > 1
        )

        for reason, count in gold.health_problems_dropped.items():
            health["rows_dropped_by_reason"][reason] = (
                health["rows_dropped_by_reason"].get(reason, 0) + count
            )

        for name, availability_key in DATA_TYPE_AVAILABILITY.items():
            counts["data_available"][name] += bool(
                case.tool_data.data_availability.get(availability_key)
            )

        add_ecog_counts(counts, gold, case_ecog)
        add_pet_qc_counts(counts, gold)
        ecog_items_per_case.setdefault(group, []).append(
            gold.ecog_item_count or 0
        )

    for group, counts in groups.items():
        if entries_per_case.get(group):
            counts["health_problems"]["median_entries_per_case"] = (
                statistics.median(entries_per_case[group])
            )
            counts["health_problems"]["max_entries_per_case"] = max(
                entries_per_case[group]
            )

        if ecog_items_per_case.get(group):
            counts["ecog"]["median_items_per_case"] = statistics.median(
                ecog_items_per_case[group]
            )
            counts["ecog"]["max_items_per_case"] = max(
                ecog_items_per_case[group]
            )

    return groups


def build_report(
    cases: list[AgentCase],
    golds: list[GoldEvaluationData],
    medication_exclusions: Counter[str],
    spanning_cognitive_drugs: Counter[str],
    dictionary_found: bool,
    mri_outlier_missing: dict | None = None,
    only_failed_scans: int = 0,
    ecog: list[EcogItems] | None = None,
) -> dict:
    """Summarize a build as counts only, with no participant identifiers."""

    comparisons = Counter(diagnosis_comparison(gold) for gold in golds)
    no_description: Counter[str] = Counter()
    masked_by_source: Counter[str] = Counter()

    for gold in golds:
        no_description.update(gold.health_problems_no_description_by_category)
        masked_by_source.update(gold.health_problems_masked_by_source)

    ecog_statuses = Counter(item.status for item in ecog or [])
    mismatch_pairs = Counter(
        f"{gold.gold_cognitive_state}|{gold.dxsum_diagnosis_at_index}"
        for gold in golds
        if diagnosis_comparison(gold) == "mismatch"
    )

    return {
        "cases_built": len(cases),
        "data_dictionary_found": dictionary_found,
        "diagnosis_vs_dxsum": dict(sorted(comparisons.items())),
        "diagnosis_mismatch_cohort_vs_dxsum": dict(
            sorted(mismatch_pairs.items())
        ),
        "selected_mri_flag_vs_cohort": dict(
            sorted(
                Counter(mri_flag_comparison(gold) for gold in golds).items()
            )
        ),
        "cases_with_only_failed_scans_in_window": only_failed_scans,
        "selected_scan_acquisition_match": acquisition_match_counts(golds),
        "mri_outlier_missing_values": mri_outlier_missing,
        "cognitive_index_rows": cognitive_index_row_counts(cases),
        "health_problems_masked_by_source": dict(
            sorted(masked_by_source.items())
        ),
        "health_problems_no_description_by_category": dict(
            sorted(no_description.items())
        ),
        "medications_excluded_by_reason": dict(
            sorted(medication_exclusions.items())
        ),
        "start_date_spans_index_cognitive_drugs": {
            "total": sum(spanning_cognitive_drugs.values()),
            "by_diagnosis": {
                group: spanning_cognitive_drugs[group]
                for group in sorted(
                    {*DIAGNOSIS_GROUPS, *spanning_cognitive_drugs}
                )
            },
        },
        "ecog_cases_by_status": {
            status: ecog_statuses[status] for status in ECOG_STATUSES
        },
        # The patient says "not recorded" for cases without a value.
        "patient_education_years": education_counts(cases),
        "by_diagnosis_group": diagnosis_group_counts(cases, golds, ecog),
    }


# MRIQC SeriesQC codes, from the data dictionary, and the names used in the report.
MRIQC_SERIES_QC = {"-1": "not_assessed", "1": "pass", "4": "fail"}
NO_MRIQC_ROW = "no_mriqc_row"
NO_IMAGE_ID = "no_image_id"
NO_MATCH_RECORD = "no_match_record"


def find_mriqc_table(data_dir: Path) -> Path | None:
    """The newest MRIQC*.csv (ADNI's MRI quality ratings) under the data folder."""

    candidates = [
        path
        for path in Path(data_dir).rglob("*.csv")
        if re.match(r"MRIQC(_|$)", path.stem.upper())
    ]

    if not candidates:
        return None

    return max(candidates, key=ADNIDataAdapter._release_key)


def normalize_image_id(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    text = text[1:] if text[:1] in {"I", "i"} else text
    text = text[:-2] if text.endswith(".0") else text
    return text or None


def mriqc_ratings(path: Path | None, image_ids: set[str]) -> dict[str, str]:
    """image ID -> SeriesQC rating, for the index scans only."""

    if path is None:
        return {}

    ratings: dict[str, str] = {}

    # read_csv_rows upper-cases column names (LONIImage, image_id, SeriesQC).
    for row in read_csv_rows(path):
        image_id = normalize_image_id(row.get("LONIIMAGE") or row.get("IMAGE_ID"))

        if image_id not in image_ids:
            continue

        code = str(row.get("SERIESQC", "")).strip()
        code = code[:-2] if code.endswith(".0") else code
        ratings[image_id] = MRIQC_SERIES_QC.get(code, f"code_{code or 'blank'}")

    return ratings


def confusion(pairs: list[tuple[str | None, str | None]], predicted: tuple[str, ...], actual: tuple[str, ...]) -> dict:
    """{gold: {model label: count}}; cases without a gold diagnosis are left out."""

    return {
        gold: {
            label: sum(1 for p, g in pairs if p == label and g == gold)
            for label in predicted
        }
        for gold in actual
    }


def score_near_cutoff_by_group(
    cases: list[AgentCase],
    golds: list[GoldEvaluationData],
    thresholds: dict,
) -> dict[str, int]:
    """Cases whose raw score lies so near a cut-off that the score as shown
    and diagnose_from_mri's score_scale give another class than the model's
    label (which is what the agent is shown), by gold diagnosis group."""

    counts = {group: 0 for group in (*DIAGNOSIS_GROUPS, NO_GOLD_DIAGNOSIS)}

    for case, gold in zip(cases, golds):
        block = case.tool_data.mri_model

        if mri_model_available(block) and shown_score_disagrees(block["score"], thresholds):
            counts[diagnosis_group(gold)] += 1

    return counts


def mri_model_common_report(
    cases: list[AgentCase],
    golds: list[GoldEvaluationData],
    mriqc_path: Path | None,
    thresholds: dict,
) -> dict:
    """Counts only, by gold diagnosis group: how the original acquisition was
    matched, MRIQC ratings of that original, scores near a cutoff, and both
    label settings against the gold diagnosis (available cases)."""

    groups = [*DIAGNOSIS_GROUPS, NO_GOLD_DIAGNOSIS]
    image_ids = {
        normalize_image_id(gold.mri_model_original_image_id)
        for gold in golds
        if gold.mri_model_original_image_id is not None
    }
    ratings = mriqc_ratings(mriqc_path, image_ids)
    rating_names = [*MRIQC_SERIES_QC.values()]
    quality = {group: Counter() for group in groups}
    matching = {group: Counter() for group in groups}

    for gold in golds:
        group = diagnosis_group(gold)
        method = gold.mri_model_match_method or NO_MATCH_RECORD
        matching[group][method] += 1

        if method in EXACT_METHODS:
            matching[group]["exact_match"] += 1
        elif method in SAME_SESSION_METHODS:
            matching[group]["same_session"] += 1

        if gold.mri_model_match_tie_step:
            matching[group][f"same_session_tie:{gold.mri_model_match_tie_step}"] += 1

        image_id = normalize_image_id(gold.mri_model_original_image_id)
        rating = (
            NO_IMAGE_ID if image_id is None else ratings.get(image_id, NO_MRIQC_ROW)
        )
        quality[group][rating] += 1

        if rating not in rating_names:
            rating_names.append(rating)

    available = [gold for gold in golds if gold.mri_model_available]

    return {
        "thresholds": {key: thresholds[key] for key in ("t_nc", "t_de", "source")},
        "score_near_cutoff_by_group": score_near_cutoff_by_group(cases, golds, thresholds),
        "original_scan_match_by_group": {
            group: {
                name: matching[group][name]
                for name in (
                    *MATCH_METHODS,
                    *(f"same_session_tie:{step}" for step in TIE_STEPS),
                    "exact_match",
                    "same_session",
                    NO_MATCH_RECORD,
                )
            }
            for group in groups
        },
        "mriqc_table_found": mriqc_path is not None,
        "mriqc_series_qc_of_original_scans_by_group": {
            group: {name: quality[group][name] for name in rating_names}
            for group in groups
        },
        "confusion_nc_mci_de_vs_gold": confusion(
            [(gold.mri_model_label_nc_mci_de, gold.gold_cognitive_state) for gold in available],
            DIAGNOSIS_GROUPS,
            DIAGNOSIS_GROUPS,
        ),
    }


PROGRESSION_OUTCOMES = (PROGRESSION_AVAILABLE, *PROGRESSION_UNAVAILABLE_REASONS)


def progression_model_report(
    golds: list[GoldEvaluationData],
    outcomes: list[tuple[str, str | None]],
    bundle: dict | None,
) -> dict:
    """Available and unavailable L2C-FNN results per group, counts only."""

    def counts(selected: list[int]) -> dict:
        table = {
            group: {outcome: 0 for outcome in PROGRESSION_OUTCOMES}
            for group in sorted({diagnosis_group(golds[i]) for i in selected})
        }
        reasons: Counter[str] = Counter()

        for i in selected:
            outcome, reason = outcomes[i]
            table[diagnosis_group(golds[i])][outcome] += 1

            if reason is not None:
                reasons[reason] += 1

        return {
            "cases": len(selected),
            "available": sum(outcomes[i][0] == PROGRESSION_AVAILABLE for i in selected),
            "by_group": table,
            "unavailable_by_reason": dict(sorted(reasons.items())),
        }

    return {
        "bundle_id": (bundle or {}).get("bundle_id"),
        "cohort": counts(list(range(len(golds)))),
    }


MRI_OUTCOMES = (DECISION_PRIMARY, DECISION_FALLBACK, DECISION_UNAVAILABLE)
NOT_RATED = "not_rated"


def mri_model_report(
    cases: list[AgentCase],
    golds: list[GoldEvaluationData],
    outcomes: list[tuple[str, str | None]],
    mriqc_path: Path | None,
    thresholds: dict,
    primary: str,
) -> dict:
    """Counts only, by gold diagnosis group: available via the primary
    variant, via the fallback, or unavailable (by reason); the variant used;
    both variants' QC; how the original scan was matched, its MRIQC rating,
    and the confusion matrices of the available cases."""

    common = mri_model_common_report(cases, golds, mriqc_path, thresholds)
    groups = [*DIAGNOSIS_GROUPS, NO_GOLD_DIAGNOSIS]
    by_group = {group: Counter() for group in groups}
    reasons = {group: Counter() for group in groups}
    used = {group: Counter() for group in groups}
    qc = {variant: {group: Counter() for group in groups} for variant in VARIANTS}

    for gold, (outcome, reason) in zip(golds, outcomes):
        group = diagnosis_group(gold)
        by_group[group][outcome] += 1

        if reason:
            reasons[group][reason] += 1

        if gold.mri_model_variant:
            used[group][gold.mri_model_variant] += 1

        for variant in VARIANTS:
            qc[variant][group][(gold.mri_model_qc_by_variant or {}).get(variant) or NOT_RATED] += 1

    return {
        "thresholds": common["thresholds"],
        "preprocessing_rule_version": "v3",
        "primary_variant": primary,
        "by_diagnosis_group": {
            group: {outcome: by_group[group][outcome] for outcome in MRI_OUTCOMES} for group in groups
        },
        "unavailable_reason_by_group": {
            group: {reason: reasons[group][reason] for reason in MRI_UNAVAILABLE_REASONS} for group in groups
        },
        "variant_used_by_group": {
            group: {variant: used[group][variant] for variant in VARIANTS} for group in groups
        },
        "qc_by_variant_by_group": {
            variant: {
                group: {value: qc[variant][group][value]
                        for value in ("pass", "fail_tissue", "fail_cut", "fail_other", NOT_RATED)}
                for group in groups
            }
            for variant in VARIANTS
        },
        **{key: common[key] for key in (
            "original_scan_match_by_group",
            "mriqc_table_found",
            "mriqc_series_qc_of_original_scans_by_group",
            "score_near_cutoff_by_group",
            "confusion_nc_mci_de_vs_gold",
        )},
    }


def build_adni_files(
    data_dir: str | Path,
    cohort_file: str | Path,
    out_dir: str | Path,
    lookback_months: int = DEFAULT_LOOKBACK_MONTHS,
    mri_thresholds: str | Path = THRESHOLD_CONFIG_PATH,
    mri_results: str | Path | None = None,
    progression_model_results: str | Path | None = None,
) -> tuple[list[Path], list[Path], dict]:
    """Build and validate normalized files for selected cohort rows.

    Cases go to ``<out_dir>/adni_cases`` and gold to ``<out_dir>/adni_gold``.
    A counts-only report goes to ``<out_dir>/build_report.json``.

    With ``mri_results`` (the folder mri_model/select_mri_results.py made from
    both variants' run_qiu.py folders), each case uses the config's
    primary_variant if its QC is pass, otherwise the other variant if its QC
    is pass, otherwise it is unavailable; the folder is checked again against
    the config, preprocess.sh and the recorded hashes. The result goes to
    tool_data.mri_model; the variant used, both QC values and the reason go
    to gold only. Without the option the build has no MRI-model results.

    With ``progression_model_results`` (the run_l2c.py output folder), each
    case's L2C-FNN result is stored in tool_data.progression_model
    (probabilities and most likely state only) and in gold (with the reason
    and the bundle record). Every result must come from one bundle. The
    bundle record (no participant data) is written to
    ``<out_dir>/progression_model_bundle.json`` for the run JSON. Without
    the option the build is unchanged.
    """

    use_mri = mri_results is not None

    mri_outcomes: list[tuple[str, str | None]] = []
    progression_outcomes: list[tuple[str, str | None]] = []
    progression_bundles: list[dict] = []
    use_progression_model = progression_model_results is not None

    if use_progression_model and not Path(progression_model_results).is_dir():
        raise FileNotFoundError(
            f"--progression-model-results is not a folder: {progression_model_results}"
        )

    cohort_rows = read_csv_rows(cohort_file)

    if use_mri:
        mri_config = load_threshold_config(mri_thresholds)
        selected_mri = CollectedResults(Path(mri_results), mri_config)
        # Every case is checked before any file is written.
        mri_decisions = selected_mri.decide(
            [f"adni_{normalize_rid(row.get('RID'))}" for row in cohort_rows]
        )

    participant_ids = {
        normalize_rid(row.get("RID"))
        for row in cohort_rows
    }
    adapter = ADNIDataAdapter(
        data_dir=data_dir,
        participant_ids=participant_ids,
        lookback_months=lookback_months,
    )
    cases_dir = Path(out_dir) / CASES_SUBDIRECTORY
    gold_dir = Path(out_dir) / GOLD_SUBDIRECTORY
    cases_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)
    case_paths: list[Path] = []
    gold_paths: list[Path] = []
    cases: list[AgentCase] = []
    golds: list[GoldEvaluationData] = []
    medication_exclusions: Counter[str] = Counter()
    spanning_cognitive_drugs: Counter[str] = Counter()
    only_failed_scans = 0
    ecog: list[EcogItems] = []

    for cohort_row in cohort_rows:
        case = adapter.build_case(cohort_row)
        gold = adapter.build_gold(cohort_row, case=case)

        if use_mri:
            if case.case_id not in mri_decisions:
                raise ValueError("A case was not among the MRI-model decisions.")

            mri_outcomes.append(
                attach_mri_model(case, gold, mri_decisions[case.case_id], selected_mri.primary)
            )

        if use_progression_model:
            outcome, reason, record = attach_progression_model(
                case, gold, Path(progression_model_results)
            )
            progression_outcomes.append((outcome, reason))

            if record is not None:
                progression_bundles.append(record)

        # Revalidate serialized shapes before writing either file.
        case_payload = case.model_dump(mode="json")
        gold_payload = gold.model_dump(mode="json")
        AgentCase.model_validate(case_payload)
        GoldEvaluationData.model_validate(gold_payload)

        case_path = cases_dir / f"{case.case_id}.json"
        gold_path = gold_dir / f"{gold.case_id}.json"
        case_path.write_text(
            json.dumps(case_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        gold_path.write_text(
            json.dumps(gold_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        case_paths.append(case_path)
        gold_paths.append(gold_path)
        cases.append(case)
        golds.append(gold)
        normalized_row = normalized_cohort_row(cohort_row)
        cohort = CohortIndex.from_row(normalized_row)
        ecog.append(
            adapter.ecog_items(
                cohort.rid,
                cohort.index_date,
                cohort.viscode,
                cohort_value(normalized_row, "PHASE"),
            )
        )
        only_failed_scans += adapter.only_failed_scans_in_window(
            cohort.rid,
            cohort.index_date,
        )

        for reason, medication in adapter.excluded_medications(
            cohort.rid,
            cohort.index_date,
        ):
            medication_exclusions[reason] += 1

            if (
                reason == "start_date_spans_index"
                and is_cognitive_drug(medication)
            ):
                spanning_cognitive_drugs[diagnosis_group(gold)] += 1

    report = build_report(
        cases,
        golds,
        medication_exclusions,
        spanning_cognitive_drugs,
        dictionary_found=adapter.dictionary_path is not None,
        mri_outlier_missing=adapter.mri_outlier_missing_counts(),
        only_failed_scans=only_failed_scans,
        ecog=ecog,
    )

    if any(
        "INDEX_MRI_DATE" in normalized_cohort_row(row)
        for row in cohort_rows
    ):
        report["selected_scan_vs_cohort_index_mri_date"] = (
            index_scan_counts(golds)
        )

    if use_mri:
        report["mri_model"] = mri_model_report(
            cases,
            golds,
            mri_outcomes,
            find_mriqc_table(Path(data_dir)),
            mri_config,
            selected_mri.primary,
        )

    if use_progression_model:
        distinct = {json.dumps(record, sort_keys=True) for record in progression_bundles}

        if len(distinct) > 1:
            raise ValueError(
                "The progression-model results come from more than one bundle; "
                "rerun run_l2c.py so every case uses the same one."
            )

        bundle = progression_bundles[0] if progression_bundles else None
        report["progression_model"] = progression_model_report(
            golds, progression_outcomes, bundle
        )

        if bundle is not None:
            (Path(out_dir) / BUNDLE_RECORD_FILE).write_text(
                json.dumps(bundle, indent=2) + "\n", encoding="utf-8"
            )

    (Path(out_dir) / REPORT_FILE_NAME).write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    return case_paths, gold_paths, report


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the case-builder command-line parser.

    Paths are plain ``Path`` values and are never globbed or passed through a
    shell, so unusual characters such as ``|`` are safe.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Directory containing the ADNI CSV exports and DATADIC*.csv.",
    )
    parser.add_argument(
        "--cohort",
        required=True,
        type=Path,
        help="Cohort CSV with one row per participant.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help=(
            "Output directory, outside the repository (e.g. $ADNI_WORK_DIR/cases). "
            f"Files go to {CASES_SUBDIRECTORY}/ and {GOLD_SUBDIRECTORY}/."
        ),
    )
    parser.add_argument(
        "--lookback-months",
        type=int,
        default=DEFAULT_LOOKBACK_MONTHS,
        help=(
            "How far before the index date a measurement can still be the "
            "index view (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--mri-results",
        type=Path,
        default=None,
        help=(
            "The folder python -m mri_model.select_mri_results made (decisions.json and "
            "the result used for each case). Without it the build has no MRI-model results."
        ),
    )
    parser.add_argument(
        "--mri-thresholds",
        type=Path,
        default=THRESHOLD_CONFIG_PATH,
        help="Threshold config the results must match (default: %(default)s).",
    )
    parser.add_argument(
        "--progression-model-results",
        type=Path,
        default=None,
        help=(
            "run_l2c.py output folder. Stores each case's Zhang et al. 2025 "
            "L2C-FNN result for predict_progression."
        ),
    )
    return parser


def main(arguments: list[str] | None = None) -> int:
    parser = build_argument_parser()
    parsed = parser.parse_args(arguments)

    if inside_repository(parsed.out_dir):
        parser.error("--out-dir must be outside the repository: the cases and gold hold ADNI data.")

    try:
        case_paths, gold_paths, report = build_adni_files(
            data_dir=parsed.data_dir,
            cohort_file=parsed.cohort,
            out_dir=parsed.out_dir,
            lookback_months=parsed.lookback_months,
            mri_thresholds=parsed.mri_thresholds,
            mri_results=parsed.mri_results,
            progression_model_results=parsed.progression_model_results,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(
        f"Built {len(case_paths)} validated case files in "
        f"{parsed.out_dir / CASES_SUBDIRECTORY}."
    )
    print(
        f"Built {len(gold_paths)} validated hidden-gold files in "
        f"{parsed.out_dir / GOLD_SUBDIRECTORY}."
    )
    print("Build report (counts only):")
    print(json.dumps(report, indent=2))

    if not report["data_dictionary_found"]:
        print(
            "WARNING: no DATADIC*.csv under --data-dir. Medical history, "
            "family history and INITHEALTH categories could not be decoded, "
            "and no case has ECog-Pt items."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
