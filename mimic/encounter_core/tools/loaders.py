"""Load backend cases and encounter-start records by case_id."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from encounter_core.datasets import DATASETS, ECHO, DatasetSpec
from encounter_core.media_paths import relocate_backend

DATASET_DIR = ECHO.dataset_dir
PHYSICIAN_PATIENT_CASES_DIR = ECHO.cases_dir


def spec_for(dataset: str = "echo") -> DatasetSpec:
    if dataset not in DATASETS:
        raise KeyError(f"Unknown dataset {dataset!r}. Choose from {sorted(DATASETS)}")
    return DATASETS[dataset]


def cases_dir(*, dataset: str = "echo") -> Path:
    return spec_for(dataset).cases_dir


def backend_path(*, subset: str = "initial", dataset: str = "echo") -> Path:
    if subset != "initial":
        raise ValueError("Only subset='initial' is wired in the shared loader.")
    return spec_for(dataset).backend_initial


def encounter_path(*, subset: str = "initial", dataset: str = "echo") -> Path:
    if subset != "initial":
        raise ValueError("Only subset='initial' is wired in the shared loader.")
    return spec_for(dataset).encounter_initial


CASES_DIR = PHYSICIAN_PATIENT_CASES_DIR
DEFAULT_BACKEND = CASES_DIR / "echo_case_bundles_definitive.jsonl"
DEFAULT_ENCOUNTER = CASES_DIR / "encounter_start_definitive.jsonl"
INITIAL_BACKEND = ECHO.backend_initial
INITIAL_ENCOUNTER = ECHO.encounter_initial


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_jsonl_index(path: Path, key: str = "case_id") -> dict[str, dict[str, Any]]:
    return {row[key]: row for row in load_jsonl(path)}


def load_backend_case(
    case_id: str,
    path: Path | None = None,
) -> dict[str, Any]:
    path = path or DEFAULT_BACKEND
    index = load_jsonl_index(path)
    if case_id not in index:
        raise KeyError(f"case_id {case_id!r} not found in {path}")
    return relocate_backend(index[case_id])


def load_encounter(
    case_id: str,
    path: Path | None = None,
) -> dict[str, Any]:
    path = path or DEFAULT_ENCOUNTER
    index = load_jsonl_index(path)
    if case_id not in index:
        raise KeyError(f"case_id {case_id!r} not found in {path}")
    return index[case_id]
