"""Per-encounter state and audit logging."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from cancer_agentic.cancers import CancerProfile, get_profile
from cancer_agentic.dataset import CancerCase


@dataclass
class EncounterState:
    ct_read: bool = False
    organs_segmented: bool = False
    # Lesion (tumor) segmentation worked, for whichever cancer is being assessed.
    lesions_segmented: bool = False
    liver_segments_segmented: bool = False
    pancreas_parts_segmented: bool = False
    volumes_computed: bool = False
    tumor_organ_located: bool = False
    liver_lesion_segment_located: bool = False
    pancreas_lesion_part_located: bool = False
    staging_information_provided: bool = False
    ct_reasoning_completed: bool = False
    submitted: bool = False
    report: str | None = None
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    tool_cache: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def liver_lesions_segmented(self) -> bool:
        """Original liver-only name for `lesions_segmented`."""
        return self.lesions_segmented

    @liver_lesions_segmented.setter
    def liver_lesions_segmented(self, value: bool) -> None:
        self.lesions_segmented = value


@dataclass
class EncounterContext:
    case: CancerCase
    state: EncounterState = field(default_factory=EncounterState)
    segmentation_device: str = "cuda"
    conda_env: str = "cancerverse"
    use_reference_masks: bool = False
    case_timeout_seconds: float = 15 * 60
    started_at: float = field(default_factory=time.monotonic)
    token_usage: dict[str, int] = field(default_factory=dict)

    @property
    def cancer(self) -> str:
        return self.case.cancer

    @property
    def profile(self) -> CancerProfile:
        return get_profile(self.case.cancer)

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def remaining_seconds(self) -> float:
        return self.case_timeout_seconds - self.elapsed_seconds()

    def log_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        *,
        duration_seconds: float = 0.0,
    ) -> None:
        self.state.tool_log.append(
            {
                "tool": name,
                "arguments": arguments,
                "result": result,
                "duration_seconds": round(duration_seconds, 2),
                "seconds_since_start": round(self.elapsed_seconds(), 2),
            }
        )
