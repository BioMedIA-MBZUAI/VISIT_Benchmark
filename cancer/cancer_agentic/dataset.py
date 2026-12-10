"""CancerVerse cohort loading for the liver, kidney, and pancreas cancer sets."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from cancer_agentic.cancers import DEFAULT_CANCER, get_profile
from cancer_agentic.config import SETTINGS, Settings


@dataclass(frozen=True)
class CancerCase:
    case_id: str
    # CancerVerse tops the age out as "above 89", so an age may be text.
    age: int | str
    sex: str
    phase: str
    ct_path: Path
    reference_report: str
    icd10_code: str
    cancer: str = DEFAULT_CANCER
    # True for rows that come only from the v2 metadata CSV.
    added: bool = False

    @property
    def patient_private(self) -> dict[str, str | int]:
        return {
            "age": self.age,
            "sex": self.sex,
            "cancer_context": f"The patient has {get_profile(self.cancer).noun}.",
        }


def parse_age(value: str) -> int | str:
    value = value.strip()
    return int(value) if value.isdigit() else value


EXCLUDED_CASES_FILE = Path(__file__).resolve().parent.parent / "excluded_cases.txt"


def excluded_case_ids(path: Path = EXCLUDED_CASES_FILE) -> set[str]:
    """Case IDs listed in excluded_cases.txt (one per line, '#' starts a comment)."""
    if not path.is_file():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.add(line)
    return ids


def load_cases(
    settings: Settings = SETTINGS,
    *,
    include_excluded: bool = False,
    cancer: str = DEFAULT_CANCER,
) -> list[CancerCase]:
    """Load one cancer's cases, skipping excluded cases unless asked.

    The original metadata rows come first, in order, then the v2 rows whose ID
    is not in the original CSV (marked `added`). Only the liver cohort has an
    exclusion list (excluded_cases.txt). The reference report is kept out of
    the agent tools.
    """
    profile = get_profile(cancer)
    excluded: set[str] = set()
    if not include_excluded and profile.excluded_file:
        excluded = excluded_case_ids(EXCLUDED_CASES_FILE.with_name(profile.excluded_file))
    metadata_csv = profile.metadata_csv(settings)
    root = profile.cancerverse_root(settings)
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    rows: list[tuple[dict[str, str], bool]] = []
    with metadata_csv.open(newline="", encoding="utf-8-sig") as handle:
        rows += [(row, False) for row in csv.DictReader(handle)]
    additions = profile.additions_csv(settings)
    if additions is not None and additions.is_file():
        seen = {row["CancerVerse ID"].strip() for row, _ in rows}
        with additions.open(newline="", encoding="utf-8-sig") as handle:
            rows += [(row, True) for row in csv.DictReader(handle)
                     if row["CancerVerse ID"].strip() not in seen]

    cases: list[CancerCase] = []
    for row, added in rows:
        case_id = row["CancerVerse ID"].strip()
        if case_id in excluded:
            continue
        ct_path = root / case_id / "ct.nii.gz"
        if not ct_path.is_file():
            raise FileNotFoundError(f"CT is missing for {case_id}: {ct_path}")
        cases.append(
            CancerCase(
                case_id=case_id,
                age=parse_age(row["age"]),
                sex=row["sex"].strip(),
                phase=row["phase"].strip(),
                ct_path=ct_path,
                reference_report=row["report"].strip(),
                icd10_code=row["icd10_code"].strip(),
                cancer=cancer,
                added=added,
            )
        )
    return cases


def _cap(cases: list[CancerCase], max_voxels_millions: float) -> tuple[list[CancerCase], list[str]]:
    kept, skipped = [], []
    for case in cases:
        (skipped.append(case.case_id) if ct_voxel_count(case) / 1e6 > max_voxels_millions
         else kept.append(case))
    return kept, skipped


def ct_voxel_count(case: CancerCase) -> int:
    """Number of voxels in the CT, read from the NIfTI header only."""
    import nibabel as nib

    shape = nib.load(str(case.ct_path)).shape
    count = 1
    for size in shape:
        count *= int(size)
    return count


# Benchmark cohort selection per cancer: (max CT voxels in millions, limit).
# The limit applies to the original cases only.
COHORT_SELECTION: dict[str, tuple[float, int | None]] = {
    "liver": (150, 30),
    "kidney": (165, None),
    "pancreas": (165, None),
}
COHORTS = ("expanded", "original")


def select_cases(
    *,
    max_voxels_millions: float | None = None,
    limit: int | None = None,
    cancer: str = DEFAULT_CANCER,
    cohort: str | None = None,
) -> tuple[list[CancerCase], list[str]]:
    """Cases minus excluded ones, then the size cap, then the first `limit`.

    With `cohort`, the benchmark selection in COHORT_SELECTION is used instead
    of max_voxels_millions and limit: "original" is the capped, limited
    original cases; "expanded" (the paper's cohort) adds every
    v2 addition under the size cap. Returns the selected cases and the IDs
    skipped for being too large.
    """
    if cohort is not None:
        if cohort not in COHORTS:
            raise ValueError(f"unknown cohort {cohort!r}; use one of {COHORTS}")
        cap, original_limit = COHORT_SELECTION[cancer]
        all_cases = load_cases(cancer=cancer)
        original, skipped = _cap(
            [c for c in all_cases if not c.added], cap
        )
        if original_limit is not None:
            original = original[:original_limit]
        if cohort == "original":
            return original, skipped
        added, skipped_added = _cap([c for c in all_cases if c.added], cap)
        return original + added, skipped + skipped_added
    cases = load_cases(cancer=cancer)
    skipped_large: list[str] = []
    if max_voxels_millions is not None:
        kept = []
        for case in cases:
            if ct_voxel_count(case) / 1e6 > max_voxels_millions:
                skipped_large.append(case.case_id)
            else:
                kept.append(case)
        cases = kept
    if limit is not None:
        cases = cases[:limit]
    return cases, skipped_large


def case_index(
    settings: Settings = SETTINGS, *, cancer: str = DEFAULT_CANCER
) -> dict[str, CancerCase]:
    return {
        case.case_id: case
        for case in load_cases(settings, include_excluded=True, cancer=cancer)
    }
