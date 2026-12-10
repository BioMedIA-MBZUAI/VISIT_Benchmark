"""Per-cancer settings: cohort files, masks, structures, and the tools offered.

Each encounter is about one cancer (liver, kidney, or pancreas); the cancers are
never mixed in one run. Everything that differs between them lives here so the
tools, prompts, dataset loader, and evaluation can look it up by key.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cancer_agentic.config import SETTINGS, Settings

CANCER_KEYS = ("liver", "kidney", "pancreas")
DEFAULT_CANCER = "liver"

# TotalSegmentator `total` task label ids (TotalSegmentator 2.x).
TOTALSEG_IDS = {
    "kidney_right": 2,
    "kidney_left": 3,
    "liver": 5,
    "stomach": 6,
    "pancreas": 7,
    "adrenal_gland_right": 8,
    "adrenal_gland_left": 9,
    "duodenum": 19,
    "inferior_vena_cava": 63,
    "portal_vein_and_splenic_vein": 64,
}

# AbdomenAtlas organ model (nnUNet ResEncL) label ids used for the pancreas parts.
PANCREAS_PART_LABELS = {
    32: "pancreas_head",
    33: "pancreas_body",
    34: "pancreas_tail",
}
CELIAC_TRUNK_LABELS = {11: "celiac_trunk"}

# AbdomenAtlas lesion model (Dataset225). The model exports region class values
# (regions_class_order), so a kidney tumor voxel is 3 and a pancreatic tumor
# voxel is 10. The training ids are listed too.
KIDNEY_LESION_LABELS = (3, 4, 5)
PANCREAS_LESION_LABELS = (10, 11, 12, 13)


@dataclass(frozen=True)
class CancerProfile:
    key: str
    # "liver cancer": used in prompts and the encounter message.
    noun: str
    # Settings attributes holding the cohort CSV and the CancerVerse folder.
    metadata_attr: str
    root_attr: str
    # CancerVerse manual lesion mask for this cancer (evaluation and oracle mode).
    reference_mask: str
    # Binary lesion mask the agent saves under outputs/segmentations/<case>/.
    lesion_mask: str
    # Structures TotalSegmentator `total` saves for segment_organs: {label: name}.
    organ_labels: dict[int, str]
    # Tools offered to the physician.
    tool_names: tuple[str, ...]
    # File with case IDs left out of batch runs (None: nothing is excluded).
    excluded_file: str | None = None
    # Settings attribute of the v2 CSV whose new rows are appended (None: none).
    additions_attr: str | None = None

    @property
    def organ_names(self) -> tuple[str, ...]:
        return tuple(self.organ_labels.values())

    def metadata_csv(self, settings: Settings = SETTINGS) -> Path:
        return Path(getattr(settings, self.metadata_attr))

    def additions_csv(self, settings: Settings = SETTINGS) -> Path | None:
        return Path(getattr(settings, self.additions_attr)) if self.additions_attr else None

    def cancerverse_root(self, settings: Settings = SETTINGS) -> Path:
        return Path(getattr(settings, self.root_attr))


_COMMON_START = ("ask_patient", "read_ct_scan", "segment_organs")
_COMMON_END = ("provide_staging_information", "reason_abdominal_ct")

PROFILES: dict[str, CancerProfile] = {
    "liver": CancerProfile(
        key="liver",
        noun="liver cancer",
        metadata_attr="metadata_csv",
        additions_attr="metadata_v2_csv",
        root_attr="cancerverse_root",
        reference_mask="liver_lesion.nii.gz",
        lesion_mask="liver_lesions.nii.gz",
        organ_labels={
            2: "kidney_right",
            3: "kidney_left",
            7: "pancreas",
            5: "liver",
            6: "stomach",
            64: "portal_vein_and_splenic_vein",
        },
        tool_names=(
            *_COMMON_START,
            "segment_liver_segments",
            "segment_liver_lesions",
            "compute_volumes",
            "locate_tumor_organ",
            "locate_liver_lesion_segment",
            *_COMMON_END,
            "submit_report",
        ),
        excluded_file="excluded_cases.txt",
    ),
    "kidney": CancerProfile(
        key="kidney",
        noun="kidney cancer",
        metadata_attr="kidney_metadata_csv",
        additions_attr="kidney_metadata_v2_csv",
        root_attr="kidney_cancerverse_root",
        reference_mask="kidney_lesion.nii.gz",
        lesion_mask="kidney_lesions.nii.gz",
        # Both kidneys, plus what the kidney T rules look at: the ipsilateral
        # adrenal gland (T4) and the inferior vena cava (T3b/T3c).
        organ_labels={
            TOTALSEG_IDS["kidney_right"]: "kidney_right",
            TOTALSEG_IDS["kidney_left"]: "kidney_left",
            TOTALSEG_IDS["adrenal_gland_right"]: "adrenal_gland_right",
            TOTALSEG_IDS["adrenal_gland_left"]: "adrenal_gland_left",
            TOTALSEG_IDS["inferior_vena_cava"]: "inferior_vena_cava",
        },
        tool_names=(
            *_COMMON_START,
            "segment_kidney_lesions",
            "compute_volumes",
            "locate_tumor_organ",
            *_COMMON_END,
            "submit_report",
        ),
    ),
    "pancreas": CancerProfile(
        key="pancreas",
        noun="pancreatic cancer",
        metadata_attr="pancreas_metadata_csv",
        additions_attr="pancreas_metadata_v2_csv",
        root_attr="pancreas_cancerverse_root",
        reference_mask="pancreatic_lesion.nii.gz",
        lesion_mask="pancreas_lesions.nii.gz",
        # The whole pancreas and its two neighbours the tumor can reach. The
        # head, body, and tail come from segment_pancreas_parts.
        organ_labels={
            TOTALSEG_IDS["pancreas"]: "pancreas",
            TOTALSEG_IDS["duodenum"]: "duodenum",
            TOTALSEG_IDS["stomach"]: "stomach",
        },
        tool_names=(
            *_COMMON_START,
            "segment_pancreas_parts",
            "segment_pancreas_lesions",
            "compute_volumes",
            "locate_tumor_organ",
            "locate_pancreas_lesion_part",
            *_COMMON_END,
            "submit_report",
        ),
    ),
}


def get_profile(cancer: str) -> CancerProfile:
    try:
        return PROFILES[cancer]
    except KeyError:
        raise ValueError(
            f"Unknown cancer {cancer!r}. Choose one of: {', '.join(CANCER_KEYS)}."
        ) from None
