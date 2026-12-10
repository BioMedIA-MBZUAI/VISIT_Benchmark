"""
Where encounter runs live, in one place.

    mimic_<modality>_dataset/outputs/encounters/
        <batch>/<model>/           one folder per model in a batch of runs
            <run>.jsonl            the encounter run
            <run>_scores.json      trace + follow-up scores written at the end of the run
            <run>_scores_judge-<judge>.json   GREEN per judge (run_eval.sh)
            logs/                  run and scoring logs

The current batch is RUN_BATCH (default below); the scripts read the same default.
"""

from __future__ import annotations

import os
from pathlib import Path

from encounter_core.paths import AGENTS_ROOT

DEFAULT_BATCH = "oracle_low_labs_2026-11"  # request_labs on; initial + additions cases


def batch_name() -> str:
    return os.environ.get("RUN_BATCH") or DEFAULT_BATCH


def encounters_dir(modality: str) -> Path:
    return AGENTS_ROOT / f"mimic_{modality}_dataset" / "outputs" / "encounters"


def batch_dir(modality: str, batch: str | None = None) -> Path:
    return encounters_dir(modality) / (batch or batch_name())


def batch_runs(modality: str, batch: str | None = None) -> list[Path]:
    """Run files of a batch, one folder per model."""
    return sorted(batch_dir(modality, batch).glob("*/*.jsonl"))
