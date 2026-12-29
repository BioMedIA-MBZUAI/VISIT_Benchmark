"""Select one index visit per participant, then write cohort.csv and the selection report.

cohort.csv contains RIDs. selection_report.md and selection_report.json are counts only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

import build_visits
import config
import eligibility
import report

MIN_CHANGED, MIN_CONVERTER, RANDOM = "min_changed", "min_mci_converter", "random"
OUTPUT_FILES = ("cohort.csv", "selection_report.md", "selection_report.json")


class ShortfallError(Exception):
    """A group size or a minimum cannot be met."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class SelectionOptions:
    per_group: int = 20
    seed: int = 42
    min_changed: dict[str, int] = field(default_factory=lambda: dict(config.MIN_CHANGED_DEFAULT))
    min_mci_converters: int = 5
    balance_sex: bool = False

    def minimum_changed(self, group: str) -> int:
        return self.min_changed.get(group, 0)

    def minimum_converters(self, group: str) -> int:
        return self.min_mci_converters if group == config.CONVERTER_MINIMUM_GROUP else 0


class _Visit(NamedTuple):
    row: int  # label in the visits table
    changed: bool
    converted: bool


@dataclass
class Selection:
    picks: dict[int, str] = field(default_factory=dict)  # visits row label -> SELECTED_FOR
    shortfalls: list[str] = field(default_factory=list)
    draws_skipped: dict[str, int] = field(default_factory=dict)
    sex_targets: dict[str, dict[str, int]] = field(default_factory=dict)


def _build_pools(visits: pd.DataFrame) -> dict[str, dict[int, list[_Visit]]]:
    """Per group, each eligible participant's visits, sorted by RID then date."""
    eligible = visits.loc[visits[eligibility.ELIGIBLE_COLUMN].astype(bool)]
    eligible = eligible.sort_values(["RID", "VISIT_DATE"], kind="stable")
    changed = eligible["CHANGED_SINCE_PREV"].fillna(False).astype(bool)
    converted = eligible["CONVERTED_24M"].fillna(False).astype(bool)
    pools: dict[str, dict[int, list[_Visit]]] = {group: {} for group in config.SELECTION_GROUP_ORDER}
    for row, rid, group, is_changed, is_converted in zip(
        eligible.index, eligible["RID"], eligible["DIAGNOSIS"], changed, converted
    ):
        pools[group].setdefault(int(rid), []).append(_Visit(row, bool(is_changed), bool(is_converted)))
    return pools


def _can_still_meet(
    pool: dict[int, list[_Visit]], taken: set[int], need_changed: int, need_converted: int, slots: int
) -> bool:
    """Can this group still fill `slots` and its minimums from the people left?

    One selected visit counts towards both minimums only if it qualifies for both.
    Someone with separate qualifying visits can serve only one, as they get one visit.
    """
    total = both = changed_only = converted_only = either = 0
    for rid, person_visits in pool.items():
        if rid in taken:
            continue
        total += 1
        if any(v.changed and v.converted for v in person_visits):
            both += 1
            continue
        has_changed = any(v.changed for v in person_visits)
        has_converted = any(v.converted for v in person_visits)
        changed_only += has_changed
        converted_only += has_converted
        either += has_changed or has_converted
    if total < slots:
        return False
    for n_both in range(min(both, slots) + 1):
        changed = max(0, need_changed - n_both)
        converted = max(0, need_converted - n_both)
        if (changed <= changed_only and converted <= converted_only
                and changed + converted <= either and n_both + changed + converted <= slots):
            return True
    return False


def _sex_by_participant(visits: pd.DataFrame) -> dict[int, str | None]:
    eligible = visits.loc[visits[eligibility.ELIGIBLE_COLUMN].astype(bool)]
    return {
        int(rid): (sex if isinstance(sex, str) else None)
        for rid, sex in zip(eligible["RID"], eligible["SEX"])
    }


def _sex_targets(n_female: int, n_male: int, per_group: int) -> dict[str, int]:
    """As near to half and half as the people available allow. Any odd place goes to the larger sex."""
    half, larger_half = per_group // 2, per_group - per_group // 2
    female, male = (larger_half, half) if n_female >= n_male else (half, larger_half)
    female = min(female, n_female)
    male = min(per_group - female, n_male)
    female = min(per_group - male, n_female)
    return {config.FEMALE_LABEL: female, config.MALE_LABEL: male}


def _qualifying(person_visits: list[_Visit], reason: str) -> list[_Visit]:
    if reason == MIN_CHANGED:
        return [v for v in person_visits if v.changed]
    if reason == MIN_CONVERTER:
        return [v for v in person_visits if v.converted]
    return person_visits


def _initial_shortfalls(pools: dict, options: SelectionOptions) -> list[str]:
    """Requirements that can't be met even with each group's full pool."""
    problems = []
    for group in config.SELECTION_GROUP_ORDER:
        problems += _describe_shortfalls(group, pools[group], options, "eligible")
    return problems


def _describe_shortfalls(group: str, pool: dict, options: SelectionOptions, available_as: str) -> list[str]:
    n_changed = sum(any(v.changed for v in visits) for visits in pool.values())
    n_converted = sum(any(v.converted for v in visits) for visits in pool.values())
    checks = [
        ("--per-group", options.per_group, len(pool), "participants"),
        ("--min-changed", options.minimum_changed(group), n_changed, "participants with a changed visit"),
    ]
    if options.minimum_converters(group):
        checks.append(("--min-mci-converters", options.min_mci_converters, n_converted, "participants with a converter visit"))
    return [
        f"{group}: {flag} needs {needed}, but only {have} {what} are {available_as} (short by {needed - have})"
        for flag, needed, have, what in checks if have < needed
    ]


def select(visits: pd.DataFrame, options: SelectionOptions) -> Selection:
    """Run the selection. Raises ShortfallError if a group size or a minimum can't be met."""
    pools = _build_pools(visits)
    sexes = _sex_by_participant(visits) if options.balance_sex else {}
    problems = _initial_shortfalls(pools, options)
    if problems:
        raise ShortfallError(problems)

    rng = np.random.default_rng(options.seed)
    groups = config.SELECTION_GROUP_ORDER
    taken: set[int] = set()
    result = Selection(draws_skipped={group: 0 for group in groups})

    for position, group in enumerate(groups):
        pool = pools[group]
        need_converters = options.minimum_converters(group)
        picked: list[_Visit] = []
        picked_sexes: list[str | None] = []
        targets: dict[str, int] = {}
        if options.balance_sex:
            left = [sexes[rid] for rid in pool if rid not in taken]
            targets = _sex_targets(left.count(config.FEMALE_LABEL), left.count(config.MALE_LABEL), options.per_group)
            result.sex_targets[group] = targets

        def wanted(rid: int) -> bool:
            """Is this person's sex still below its target? Always true when not balancing."""
            sex = sexes.get(rid)
            return not targets or (sex in targets and picked_sexes.count(sex) < targets[sex])

        def still_possible(rid: int, visit: _Visit) -> bool:
            """After this pick, could this group and each later group still be completed?"""
            after = taken | {rid}
            now = [*picked, visit]
            if not _can_still_meet(
                pool, after,
                options.minimum_changed(group) - sum(v.changed for v in now),
                need_converters - sum(v.converted for v in now),
                options.per_group - len(now),
            ):
                return False
            return all(
                _can_still_meet(
                    pools[later], after, options.minimum_changed(later), options.minimum_converters(later), options.per_group
                )
                for later in groups[position + 1:]
            )

        def draw(reason: str) -> tuple[int, _Visit] | None:
            """A random person and qualifying visit, skipping picks that would rule out a requirement."""
            candidates = [
                rid for rid, person_visits in pool.items()
                if rid not in taken and _qualifying(person_visits, reason)
            ]
            fallback = None
            # People who help the sex balance come first. Requirements outrank balance, so
            # the others are tried if none of those can be used.
            preferred = [rid for rid in candidates if wanted(rid)]
            others = [rid for rid in candidates if not wanted(rid)]
            for tier in (preferred, others):
                for i in rng.permutation(len(tier)):
                    rid = tier[i]
                    options_for_person = _qualifying(pool[rid], reason)
                    for j in rng.permutation(len(options_for_person)):
                        if still_possible(rid, options_for_person[j]):
                            return rid, options_for_person[j]
                        fallback = fallback or (rid, options_for_person[j])
                    result.draws_skipped[group] += 1
            return fallback

        def fill(reason: str, enough) -> None:
            while len(picked) < options.per_group and not enough():
                choice = draw(reason)
                if choice is None:
                    return
                rid, visit = choice
                taken.add(rid)
                picked.append(visit)
                picked_sexes.append(sexes.get(rid))
                result.picks[visit.row] = reason

        fill(MIN_CHANGED, lambda: sum(v.changed for v in picked) >= options.minimum_changed(group))
        fill(MIN_CONVERTER, lambda: sum(v.converted for v in picked) >= need_converters)
        fill(RANDOM, lambda: False)

        remaining_pool = {rid: visits for rid, visits in pool.items() if rid not in taken or any(v in picked for v in visits)}
        actual = [
            ("--per-group", options.per_group, len(picked)),
            ("--min-changed", options.minimum_changed(group), sum(v.changed for v in picked)),
            ("--min-mci-converters", need_converters, sum(v.converted for v in picked)),
        ]
        for flag, needed, have in actual:
            if have < needed:
                result.shortfalls.append(
                    f"{group}: {flag} needs {needed}, but only {have} could be selected, out of "
                    f"{len(remaining_pool)} participants left after earlier groups (short by {needed - have})"
                )

    if result.shortfalls:
        raise ShortfallError(result.shortfalls)
    return result


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def cohort_columns() -> list[str]:
    available = build_visits.visit_columns()
    extras = [c for c in available if c.startswith(("HAS_", "N_PRIOR_", "N_EARLIER_", "N_FUTURE_"))]
    return [
        "RID", "PHASE", "INDEX_VISCODE", "INDEX_DATE", "INDEX_AGE", "SEX", "EDUCATION", "INDEX_DIAGNOSIS",
        "PREV_DIAGNOSIS", "CHANGED_SINCE_PREV", "DX_AT_24M", "DX_AT_36M", "CONVERTED_24M", "SELECTED_FOR", *extras,
        config.INDEX_MRI_DATE_COLUMN, config.MRI_OUTLIER_ANY_COLUMN, config.MRI_OUTLIER_ANY_TRIGGERS_COLUMN,
        config.MRI_OUTLIER_TRIGGERS_COLUMN,
    ]


def _selected_visits(visits: pd.DataFrame, selection: Selection) -> pd.DataFrame:
    """The selected rows from visits, with SELECTED_FOR, in group order then by RID."""
    rows = visits.loc[list(selection.picks)].copy()
    rows["SELECTED_FOR"] = [selection.picks[label] for label in rows.index]
    order = {group: i for i, group in enumerate(config.SELECTION_GROUP_ORDER)}
    rows["_GROUP"] = rows["DIAGNOSIS"].map(order)
    return rows.sort_values(["_GROUP", "RID"], kind="stable")


def build_cohort(visits: pd.DataFrame, selection: Selection) -> pd.DataFrame:
    renamed = _selected_visits(visits, selection).rename(columns={
        "VISCODE": "INDEX_VISCODE", "VISIT_DATE": "INDEX_DATE", "AGE_AT_VISIT": "INDEX_AGE", "DIAGNOSIS": "INDEX_DIAGNOSIS",
    })
    return renamed[cohort_columns()]


def _mean_sd(values: pd.Series) -> dict:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return {
        "mean": round(float(values.mean()), 2) if len(values) else None,
        "sd": round(float(values.std()), 2) if len(values) > 1 else None,
        **report.spread(values),
    }


def _bool_counts(values: pd.Series) -> dict:
    return {
        "true": int((values == True).sum()),  # noqa: E712
        "false": int((values == False).sum()),  # noqa: E712
        "blank": int(values.isna().sum()),
    }


def _sex_counts(sexes: pd.Series) -> dict:
    female = int((sexes == config.FEMALE_LABEL).sum())
    male = int((sexes == config.MALE_LABEL).sum())
    known = female + male
    return {
        "female": female, "male": male, "unknown": int(len(sexes)) - known,
        "pct_female": round(100.0 * female / known, 1) if known else None,
    }


def _sex_balance(
    visits: pd.DataFrame, options: SelectionOptions, selection: Selection, group: str, selected: pd.DataFrame
) -> dict:
    """% female before and after selection, and how close a balanced group came."""
    eligible = visits.loc[visits[eligibility.ELIGIBLE_COLUMN].astype(bool) & (visits["DIAGNOSIS"] == group)]
    after = _sex_counts(selected["SEX"])
    balance = {
        "eligible_participants": _sex_counts(eligible.drop_duplicates("RID")["SEX"]),
        "selected": after,
    }
    if options.balance_sex:
        balance["targets"] = selection.sex_targets.get(group, {})
        balance["balanced"] = after["unknown"] == 0 and abs(after["female"] - after["male"]) <= 1
    return balance


def visit_rule_removals(visits: pd.DataFrame) -> dict:
    """Visits and participants each visit-rule change removes per group, applying the changes in order."""
    groups = config.SELECTION_GROUP_ORDER

    def by_group(mask: pd.Series) -> dict[str, pd.DataFrame]:
        return {group: visits.loc[mask & (visits["DIAGNOSIS"] == group)] for group in groups}

    def sizes(frames: dict[str, pd.DataFrame]) -> dict:
        return {g: {"visits": int(len(f)), "participants": int(f["RID"].nunique())} for g, f in frames.items()}

    current = by_group(eligibility.meets_all(visits, eligibility.RULES_BEFORE_VISIT_RULES))
    before = sizes(current)
    steps = []
    for label, rules in eligibility.VISIT_RULE_CHANGES:
        after = by_group(eligibility.meets_all(visits, rules))
        steps.append({"change": label, "removed": {
            g: {
                "visits": int(len(current[g]) - len(after[g])),
                "participants": int(current[g]["RID"].nunique() - after[g]["RID"].nunique()),
            }
            for g in groups
        }})
        current = after
    return {"applies": True, "before": before, "steps": steps, "after": sizes(current)}


def _missing_volumes_section(quality: dict | None) -> dict:
    outliers = (quality or {}).get("mri_outliers", {})
    if not outliers.get("available"):
        return {"available": False}
    return {
        "available": True,
        "dated_non_failed_scans": outliers["eligible_scans"],
        "reference_rows": outliers["reference_scans"],
        "by_column": outliers["missing_volumes"],
    }


def _scans_after_index(frame: pd.DataFrame) -> dict:
    """Scans after the index scan and on or before the visit. A scan in several visits' windows counts once."""
    column = build_visits.SCANS_AFTER_INDEX_COLUMN
    with_scans = frame.loc[frame[column].map(len) > 0]
    distinct = {(rid, date) for rid, dates in zip(with_scans["RID"], with_scans[column]) for date in dates}
    return {"scans": len(distinct), "visits": int(len(with_scans)), "participants": int(with_scans["RID"].nunique())}


def _shared_sections(
    visits: pd.DataFrame, options: SelectionOptions, settings: dict, quality: dict | None
) -> dict:
    """The parts of the report that don't depend on a cohort having been selected."""
    groups = config.SELECTION_GROUP_ORDER
    pools = _build_pools(visits)
    return {
        "parameters": {
            "seed": options.seed,
            "per_group": options.per_group,
            "min_changed": {group: options.minimum_changed(group) for group in groups},
            "min_mci_converters": options.min_mci_converters,
            "balance_sex": options.balance_sex,
            "phases": list(settings["allowed_phases"]),
            "sc_bl_max_days": settings["sc_bl_max_days"],
            "lookback_months": settings["lookback_months"],
            "same_visit_days": settings["same_visit_days"],
            "followup_tolerance_months": settings["followup_tolerance_months"],
        },
        "eligible_before_selection": {
            group: {
                "participants": len(pools[group]),
                "with_changed_visit": sum(any(v.changed for v in vs) for vs in pools[group].values()),
                "with_converter_visit": sum(any(v.converted for v in vs) for vs in pools[group].values()),
            }
            for group in groups
        },
        "visit_rule_removals": visit_rule_removals(visits),
        "scans_after_index_scan": {
            group: {
                "all_visits": _scans_after_index(visits.loc[visits["DIAGNOSIS"] == group]),
                "eligible": _scans_after_index(
                    visits.loc[visits[eligibility.ELIGIBLE_COLUMN].astype(bool) & (visits["DIAGNOSIS"] == group)],
                ),
            }
            for group in groups
        },
        "mri_visit_codes": (quality or {}).get("mri_visit_codes", {"available": False}),
        "mri_missing_volumes": _missing_volumes_section(quality),
    }


def build_failure_report(
    visits: pd.DataFrame, options: SelectionOptions, settings: dict, problems: list[str],
    quality: dict | None = None,
) -> dict:
    """The report when the cohort couldn't be selected. Counts only."""
    return {
        **_shared_sections(visits, options, settings, quality),
        "cohort_selected": False,
        "shortfalls": list(problems),
    }


def build_report(
    visits: pd.DataFrame, selection: Selection, options: SelectionOptions, settings: dict,
    quality: dict | None = None,
) -> dict:
    """Counts only: this never includes RIDs."""
    groups = config.SELECTION_GROUP_ORDER
    selected = _selected_visits(visits, selection)
    per_group = {group: selected.loc[selected["DIAGNOSIS"] == group] for group in groups}
    has_columns = [
        c for c in build_visits.visit_columns() if c.startswith("HAS_") and c != config.MRI_OUTLIER_COLUMN
    ]
    eligible = visits.loc[visits[eligibility.ELIGIBLE_COLUMN].astype(bool)]

    def demographics(frame: pd.DataFrame) -> dict:
        known_sex = frame["SEX"].dropna()
        return {
            "age": _mean_sd(frame["AGE_AT_VISIT"]),
            "education_years": _mean_sd(frame["EDUCATION"]),
            "sex_known": int(len(known_sex)),
            "pct_female": round(100.0 * float((known_sex == config.FEMALE_LABEL).mean()), 1) if len(known_sex) else None,
        }

    shared = _shared_sections(visits, options, settings, quality)
    for group in groups:
        shared["scans_after_index_scan"][group]["selected"] = _scans_after_index(per_group[group])
    return {
        **shared,
        "cohort_selected": True,
        "draws_skipped_to_keep_requirements_possible": selection.draws_skipped,
        "sex_balance": {group: _sex_balance(visits, options, selection, group, per_group[group]) for group in groups},
        "selected": {
            "per_group": {group: int(len(frame)) for group, frame in per_group.items()},
            "by_phase": {
                group: {str(k): int(v) for k, v in frame["PHASE"].value_counts().sort_index().items()}
                for group, frame in per_group.items()
            },
            "by_selected_for": {
                group: {reason: int((frame["SELECTED_FOR"] == reason).sum()) for reason in (MIN_CHANGED, MIN_CONVERTER, RANDOM)}
                for group, frame in per_group.items()
            },
        },
        "outcomes": {
            group: {
                "changed_since_prev": _bool_counts(frame["CHANGED_SINCE_PREV"]),
                "converted_24m": _bool_counts(frame["CONVERTED_24M"]),
            }
            for group, frame in per_group.items()
        },
        "availability": {
            group: {c: report.item_availability(frame, c) for c in has_columns} for group, frame in per_group.items()
        },
        "mri_outliers": {
            group: {
                "eligible": report.outlier_rates(eligible.loc[eligible["DIAGNOSIS"] == group]),
                "selected": report.outlier_rates(per_group[group]),
            }
            for group in groups
        },
        "demographics": {group: demographics(frame) for group, frame in per_group.items()},
        "history": {
            group: {
                "prior_dx_visits": report.spread(frame["N_PRIOR_DX_VISITS"].astype("float64")),
                "months_of_prior_history": report.spread(frame["MONTHS_OF_PRIOR_HISTORY"]),
                "future_dx_visits": report.spread(frame["N_FUTURE_DX_VISITS"].astype("float64")),
                "followup_months": report.spread(frame["LAST_FOLLOWUP_MONTHS"]),
            }
            for group, frame in per_group.items()
        },
    }


def _parameter_text(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k}={v}" for k, v in value.items())
    return ", ".join(value) if isinstance(value, list) else str(value)


def _sex_text(counts: dict) -> str:
    return f"{counts['female']} / {counts['male']} / {counts['unknown']}"


def _render_checks(summary: dict) -> list[str]:
    """The sections on the visit rules and the MRI visit codes."""
    table = report.markdown_table
    lines: list[str] = []
    removals = summary["visit_rule_removals"]
    if removals["applies"]:
        groups = list(removals["before"])

        def counts(values: dict) -> list[str]:
            return [f"{values[g]['visits']} / {values[g]['participants']}" for g in groups]

        lines += ["## What the visit rules removed", ""]
        lines += [
            "Visits / participants, for the index-visit rules with the settings above. Changes apply in this order, so "
            "a visit both would remove counts under the first. A participant counts as removed from a group once "
            "none of their visits in that group is left.",
            "",
        ]
        lines += table(
            ["Step", *groups],
            [
                ["Eligible before the changes", *counts(removals["before"])],
                *[[f"Removed: {s['change']}", *counts(s["removed"])] for s in removals["steps"]],
                ["Eligible after the changes", *counts(removals["after"])],
            ],
        )

    after_index = summary["scans_after_index_scan"]
    stages = [("all_visits", "All visits"), ("eligible", "Eligible"), ("selected", "Selected")]
    stages = [stage for stage in stages if all(stage[0] in values for values in after_index.values())]

    def triple(values: dict) -> str:
        return f"{values['scans']} / {values['visits']} / {values['participants']}"

    lines += ["## Scans between the index scan and the index date", ""]
    lines += [
        "Scans / visits / participants. These are non-failed scans, newer than the index scan and dated on or before "
        "the index date, such as a flagged scan passed over for an older unflagged one. They don't count as an earlier "
        "MRI. A scan in the window of several visits counts once per group.",
        "",
    ]
    lines += table(
        ["Group", *[label for _, label in stages]],
        [[g, *[triple(values[key]) for key, _ in stages]] for g, values in after_index.items()],
    )

    missing = summary["mri_missing_volumes"]
    if missing["available"]:
        lines += ["## Missing MRI volumes", ""]
        lines += [
            "Missing codes and blanks can't trigger an outlier flag and are left out of the reference. Other text that "
            "isn't a number is treated the same way, and is counted separately. A real value of zero or below is flagged.",
            "",
        ]
        lines += table(
            ["Column", "Measure", f"Missing: of {missing['dated_non_failed_scans']} dated non-failed scans",
             f"Missing: of {missing['reference_rows']} reference rows",
             "Not numeric: dated non-failed scans", "Not numeric: reference rows"],
            [
                [column, v["label"], v["dated_scans"]["missing"], v["reference_rows"]["missing"],
                 v["dated_scans"]["not_numeric"], v["reference_rows"]["not_numeric"]]
                for column, v in missing["by_column"].items()
            ],
        )

    codes = summary["mri_visit_codes"]
    lines += ["## UCSFFSX7 visit codes other than sc, bl and mNN", ""]
    if not codes["available"]:
        lines += ["UCSFFSX7 was not available.", ""]
    else:
        lines += [
            f"Counted over all {codes['scans']} scan rows, failed ones included. "
            f"{codes['blank_code']} rows have no visit code. Codes on the screening-MRI list count as bl.",
            "",
        ]
        if codes["other_codes"]:
            listed = codes["screening_mri_codes"]
            lines += table(
                ["Visit code", "Scans", "On the screening-MRI list"],
                [[c, n, "yes" if c in listed else "no"] for c, n in codes["other_codes"].items()],
            )
        else:
            lines += ["There are none.", ""]

    return lines


def render_failure_report(summary: dict) -> str:
    """The report as Markdown when the cohort couldn't be selected."""
    table = report.markdown_table
    lines = ["# Cohort selection report", "", "**No cohort was selected, so there is no cohort.csv.** Counts only.", ""]
    lines += ["## Parameters", ""]
    lines += table(["Parameter", "Value"], [[k, _parameter_text(v)] for k, v in summary["parameters"].items()])
    lines += ["## Shortfalls", "", *[f"- {s}" for s in summary["shortfalls"]], ""]
    eligible = summary["eligible_before_selection"]
    lines += ["## Eligible before selection", ""]
    lines += table(
        ["Group", "Participants", "With a changed visit", "With a converter visit"],
        [[g, v["participants"], v["with_changed_visit"], v["with_converter_visit"]] for g, v in eligible.items()],
    )
    return "\n".join([*lines, *_render_checks(summary)])


def render_report(summary: dict) -> str:
    """The selection report as Markdown."""
    params = summary["parameters"]
    groups = list(summary["selected"]["per_group"])
    table = report.markdown_table

    def by_group(label: str, get) -> list:
        return [label, *[get(summary, group) for group in groups]]

    lines = ["# Cohort selection report", "", "Counts only.", "", "## Parameters", ""]
    lines += table(
        ["Parameter", "Value"],
        [[k, _parameter_text(v)] for k, v in params.items()],
    )
    eligible = summary["eligible_before_selection"]
    lines += ["## Eligible before selection", ""]
    lines += table(
        ["Group", "Participants", "With a changed visit", "With a converter visit"],
        [[g, eligible[g]["participants"], eligible[g]["with_changed_visit"], eligible[g]["with_converter_visit"]] for g in groups],
    )
    lines += [
        "A participant eligible at visits with different diagnoses counts in each group here, "
        "but can be selected only once.",
        "",
        "Random draws skipped because they would have made a requirement impossible: "
        + ", ".join(f"{g}: {summary['draws_skipped_to_keep_requirements_possible'][g]}" for g in groups) + ".",
        "",
    ]

    lines += _render_checks(summary)

    balance = summary["sex_balance"]
    lines += ["## Sex: before and after selection", ""]
    if params["balance_sex"]:
        lines += table(
            ["Group", "% female: eligible", "% female: selected", "Eligible F / M / unknown",
             "Selected F / M / unknown", "Target F / M", "Balanced"],
            [
                [g, balance[g]["eligible_participants"]["pct_female"], balance[g]["selected"]["pct_female"],
                 _sex_text(balance[g]["eligible_participants"]), _sex_text(balance[g]["selected"]),
                 f"{balance[g]['targets'].get(config.FEMALE_LABEL)} / {balance[g]['targets'].get(config.MALE_LABEL)}",
                 "yes" if balance[g]["balanced"] else "no: as close as the pool allowed"]
                for g in groups
            ],
        )
    else:
        lines += ["`--balance-sex` was not used.", ""]
        lines += table(
            ["Group", "% female: eligible", "% female: selected", "Eligible F / M / unknown", "Selected F / M / unknown"],
            [
                [g, balance[g]["eligible_participants"]["pct_female"], balance[g]["selected"]["pct_female"],
                 _sex_text(balance[g]["eligible_participants"]), _sex_text(balance[g]["selected"])]
                for g in groups
            ],
        )

    selected = summary["selected"]
    phases = sorted({p for g in groups for p in selected["by_phase"][g]})
    known = list(config.PHASE_ORDER)
    phases.sort(key=lambda p: known.index(p) if p in known else len(known))
    lines += ["## Selected", ""]
    lines += table(
        ["Group", "Selected", *phases, MIN_CHANGED, MIN_CONVERTER, RANDOM],
        [
            [g, selected["per_group"][g], *[selected["by_phase"][g].get(p, 0) for p in phases],
             *[selected["by_selected_for"][g][r] for r in (MIN_CHANGED, MIN_CONVERTER, RANDOM)]]
            for g in groups
        ],
    )

    lines += ["## Diagnosis change at the selected visit", ""]
    outcomes = summary["outcomes"]
    lines += table(
        ["Group", "Changed since prev: true", "false", "blank", "Converted by 24M: true", "false", "blank"],
        [
            [g, *[outcomes[g]["changed_since_prev"][k] for k in ("true", "false", "blank")],
             *[outcomes[g]["converted_24m"][k] for k in ("true", "false", "blank")]]
            for g in groups
        ],
    )

    availability = summary["availability"]
    items = list(availability[groups[0]]) if groups else []
    lines += ["## Availability in the selected cohort", ""]
    lines += table(
        ["Item", *groups],
        [
            [item, *[
                f"{availability[g][item]['pct']}%" if availability[g][item]["pct"] is not None
                else availability[g][item]["status"] for g in groups
            ]]
            for item in items
        ],
    )

    outliers = summary["mri_outliers"]
    lines += ["## MRI outlier flag", ""]
    lines += [
        "A visit is flagged if its index scan is flagged, which happens only when every non-failed scan in the "
        "lookback is flagged. Any flagged scan in the lookback is reported separately.",
        "",
    ]

    def rate(values: dict) -> str:
        return f"{values['flagged_participants']} of {values['participants']} ({values['pct_participants']}%)"

    stages = (("Eligible", "eligible"), ("Selected", "selected"))
    lines += table(
        ["Group", *[f"{name}: participants flagged" for name, _ in stages], "Eligible: visits flagged",
         "Eligible: participants with any flagged scan in the lookback", "Selected: participants with any flagged scan in the lookback"],
        [
            [g, *[rate(outliers[g][key]) for _, key in stages],
             f"{outliers[g]['eligible']['flagged_visits']} of {outliers[g]['eligible']['visits']}"
             f" ({outliers[g]['eligible']['pct_visits']}%)",
             outliers[g]["eligible"]["any_flagged_scan_in_window_participants"],
             outliers[g]["selected"]["any_flagged_scan_in_window_participants"]]
            for g in groups
        ],
    )
    lines += ["Visits whose index scan each measure flagged (a visit can count under more than one):", ""]
    measures = sorted({m for g in groups for key in ("eligible", "selected") for m in outliers[g][key]["by_measure"]})
    lines += table(
        ["Measure", *[f"{g}: eligible" for g in groups], *[f"{g}: selected" for g in groups]],
        [
            [m, *[outliers[g]["eligible"]["by_measure"].get(m, 0) for g in groups],
             *[outliers[g]["selected"]["by_measure"].get(m, 0) for g in groups]]
            for m in measures
        ],
    )

    demographics = summary["demographics"]

    def mean_sd(values: dict) -> str:
        return f"{values['mean']} ({values['sd']})"

    def median_iqr(values: dict) -> str:
        return f"{values['median']} ({values['q1']}–{values['q3']})"

    lines += ["## Demographics", ""]
    lines += table(
        ["Group", "Age: mean (SD)", "Age: median (IQR)", "% female", "Education: mean (SD)", "Education: median (IQR)"],
        [
            [g, mean_sd(demographics[g]["age"]), median_iqr(demographics[g]["age"]), demographics[g]["pct_female"],
             mean_sd(demographics[g]["education_years"]), median_iqr(demographics[g]["education_years"])]
            for g in groups
        ],
    )

    history = summary["history"]

    def median_range(values: dict) -> str:
        return f"{values['median']} ({values['min']}–{values['max']})"

    lines += ["## Prior visits and follow-up: median (range)", ""]
    lines += table(
        ["Group", "Prior diagnosis visits", "Months of prior history", "Future diagnosis visits", "Follow-up months"],
        [
            [g, median_range(history[g]["prior_dx_visits"]), median_range(history[g]["months_of_prior_history"]),
             median_range(history[g]["future_dx_visits"]), median_range(history[g]["followup_months"])]
            for g in groups
        ],
    )
    return "\n".join(lines)


def _write_report(summary: dict, markdown: str, out_dir: Path) -> None:
    (out_dir / "selection_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out_dir / "selection_report.md").write_text(markdown, encoding="utf-8")


def run(
    visits: pd.DataFrame, options: SelectionOptions, settings: dict, out_dir: Path,
    quality: dict | None = None,
) -> dict:
    """Select and write all three outputs. Older ones are removed first, so a failed run can't leave them behind.

    If the cohort can't be selected, the report still says why, there is no cohort.csv, and the error is raised.
    """
    out_dir = Path(out_dir)
    for name in OUTPUT_FILES:
        (out_dir / name).unlink(missing_ok=True)
    try:
        selection = select(visits, options)
    except ShortfallError as error:
        summary = build_failure_report(visits, options, settings, error.problems, quality)
        _write_report(summary, render_failure_report(summary), out_dir)
        raise
    build_cohort(visits, selection).to_csv(out_dir / "cohort.csv", index=False, date_format="%Y-%m-%d")
    summary = build_report(visits, selection, options, settings, quality)
    _write_report(summary, render_report(summary), out_dir)
    return summary
