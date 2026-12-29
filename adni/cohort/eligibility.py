"""The index-visit rules of the paper cohort, defined as data.

The rules are a tuple of Requirements that must all hold. A Requirement holds when
any one of its Conds holds. visits.csv, participants.csv and the summary report
which visits meet them.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config

ELIGIBLE_COLUMN = "ELIGIBLE_INDEX_VISIT"  # visits.csv: the visit meets the index-visit rules
N_ELIGIBLE_COLUMN = "N_ELIGIBLE_INDEX_VISITS"  # participants.csv: how many of their visits do


@dataclass(frozen=True)
class Cond:
    """One test on a visits.csv column. Unavailable (blank) values never pass."""

    column: str
    op: str  # "true", "not_blank", ">=", "in", or "not_in"
    value: object = None

    def evaluate(self, visits: pd.DataFrame) -> pd.Series:
        series = visits[self.column]
        if self.op == "true":
            return series.fillna(False).astype(bool)
        if self.op == "not_blank":
            return series.notna()
        if self.op == ">=":
            return (pd.to_numeric(series, errors="coerce") >= self.value).fillna(False).astype(bool)
        if self.op == "in":
            return series.isin(self.value)
        if self.op == "not_in":
            return series.notna() & ~series.isin(self.value)
        raise ValueError(f"Unknown operator: {self.op}")


@dataclass(frozen=True)
class Requirement:
    label: str
    any_of: tuple[Cond, ...]

    def evaluate(self, visits: pd.DataFrame) -> pd.Series:
        result = pd.Series(False, index=visits.index)
        for cond in self.any_of:
            result = result | cond.evaluate(visits)
        return result


def has(column: str, label: str) -> Requirement:
    return Requirement(label, (Cond(column, "true"),))


MMSE_AT_VISIT = has("HAS_MMSE", "MMSE at the visit")
CDR_AT_VISIT = has("HAS_CDR", "CDR at the visit")
MRI_IN_LOOKBACK = has("HAS_MRI_QC_PASS", "QC-passed MRI within the lookback")
EARLIER_VISIT = Requirement(
    "At least 1 earlier visit with MMSE or MRI",
    (Cond("N_PRIOR_MMSE", ">=", 1), Cond("N_PRIOR_MRI", ">=", 1)),
)
# Separate from the index visit, and for MRI not the scan the index view uses. See
# build_visits.count_earlier_visits.
EARLIER_SEPARATE_VISIT = Requirement(
    "At least 1 earlier separate visit with MMSE, or with an MRI other than the index scan",
    (Cond("N_EARLIER_VISITS_MMSE", ">=", 1), Cond("N_EARLIER_VISITS_MRI", ">=", 1)),
)
NOT_BASELINE_INDEX = Requirement(
    "Index visit is not screening or baseline", (Cond("VISCODE", "not_in", config.NOT_INDEX_VISCODES),)
)
DX_AT_24_MONTHS = Requirement("Diagnosis at +24 months", (Cond("DX_AT_24M", "not_blank"),))
# Computed from --phases, so changing the allowed phases needs no change to the rules.
PHASE_ALLOWED = has("_IN_ALLOWED_PHASE", "Visit phase in the allowed list (--phases)")

INDEX_VISIT_DESCRIPTION = (
    "Follow-up index visit in the allowed phases (--phases); MMSE + CDR at the visit; QC-passed MRI within "
    "the lookback; an earlier separate visit with MMSE or another MRI; a diagnosis at +24 months (± tolerance)"
)
INDEX_VISIT_RULES: tuple[Requirement, ...] = (
    NOT_BASELINE_INDEX, MMSE_AT_VISIT, CDR_AT_VISIT, MRI_IN_LOOKBACK, EARLIER_SEPARATE_VISIT, DX_AT_24_MONTHS,
    PHASE_ALLOWED,
)

# For the selection report: the rules without the two visit rules, then each change that adds one.
RULES_BEFORE_VISIT_RULES: tuple[Requirement, ...] = (
    MMSE_AT_VISIT, CDR_AT_VISIT, MRI_IN_LOOKBACK, EARLIER_VISIT, DX_AT_24_MONTHS, PHASE_ALLOWED,
)
_FOLLOW_UP_ONLY: tuple[Requirement, ...] = (
    NOT_BASELINE_INDEX, MMSE_AT_VISIT, CDR_AT_VISIT, MRI_IN_LOOKBACK, EARLIER_VISIT, DX_AT_24_MONTHS, PHASE_ALLOWED,
)
VISIT_RULE_CHANGES: tuple[tuple[str, tuple[Requirement, ...]], ...] = (
    ("Index visit can't be screening or baseline", _FOLLOW_UP_ONLY),
    ("Earlier visit must be separate, and an earlier MRI can't be the index scan", INDEX_VISIT_RULES),
)


def meets_all(visits: pd.DataFrame, requirements: tuple[Requirement, ...]) -> pd.Series:
    """Which visits meet every requirement."""
    result = pd.Series(True, index=visits.index)
    for requirement in requirements:
        result = result & requirement.evaluate(visits)
    return result


def is_eligible_index_visit(visits: pd.DataFrame) -> pd.Series:
    """Which visits meet the index-visit rules."""
    return meets_all(visits, INDEX_VISIT_RULES).astype(bool)


def add_eligibility(visits: pd.DataFrame) -> pd.DataFrame:
    """Add the ELIGIBLE_INDEX_VISIT column."""
    out = visits.copy()
    out[ELIGIBLE_COLUMN] = is_eligible_index_visit(out)
    return out


def participant_funnel(visits: pd.DataFrame) -> list[dict]:
    """Participants remaining and lost as each index-visit rule is added in turn.

    A participant remains while at least one of their visits meets every
    requirement so far.
    """
    steps = [{"requirement": "All participants with a diagnosis visit",
              "participants": int(visits["RID"].nunique()), "lost": 0}]
    keep = pd.Series(True, index=visits.index)
    for requirement in INDEX_VISIT_RULES:
        keep = keep & requirement.evaluate(visits)
        remaining = int(visits.loc[keep, "RID"].nunique())
        steps.append({
            "requirement": requirement.label,
            "participants": remaining,
            "lost": steps[-1]["participants"] - remaining,
        })
    return steps
