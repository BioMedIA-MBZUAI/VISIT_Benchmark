"""Dataset locations and expected specialty / imaging tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from encounter_core.media_paths import DATASET_PACK, dataset_pack_available
from encounter_core.paths import AGENTS_ROOT

Modality = Literal["echo", "cxr", "ecg"]
Specialty = Literal["cardiology", "pulmonology"]
DatasetName = Literal["echo", "cxr", "ecg", "mixed"]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    modality: Modality
    expected_specialty: Specialty
    dataset_dir: Path
    cases_dir: Path
    backend_initial: Path
    encounter_initial: Path
    output_dir: Path | None = None

    @property
    def outputs(self) -> Path:
        return self.output_dir or (self.dataset_dir / "outputs" / "encounters")


def _echo_spec() -> DatasetSpec:
    pack_cases = DATASET_PACK / "cases" / "echo"
    if dataset_pack_available():
        cases_dir = pack_cases
        backend_initial = pack_cases / "initial_subset.jsonl"
        encounter_initial = pack_cases / "encounter_start_initial_subset.jsonl"
    else:
        cases_dir = AGENTS_ROOT / "mimic_echo_dataset" / "cases_physician_patient_only"
        backend_initial = cases_dir / "initial_subset.jsonl"
        encounter_initial = cases_dir / "encounter_start_initial_subset.jsonl"
    return DatasetSpec(
        name="echo",
        modality="echo",
        expected_specialty="cardiology",
        dataset_dir=AGENTS_ROOT / "mimic_echo_dataset",
        cases_dir=cases_dir,
        backend_initial=backend_initial,
        encounter_initial=encounter_initial,
        output_dir=AGENTS_ROOT / "mimic_echo_dataset" / "outputs" / "encounters",
    )


def _cxr_spec() -> DatasetSpec:
    pack_cases = DATASET_PACK / "cases" / "cxr"
    legacy = AGENTS_ROOT / "mimic_cxr_dataset" / "cases_physician_patient_only"
    if (pack_cases / "cxr_case_bundles_initial_subset.jsonl").is_file():
        cases_dir = pack_cases
    else:
        cases_dir = legacy
    return DatasetSpec(
        name="cxr",
        modality="cxr",
        expected_specialty="pulmonology",
        dataset_dir=AGENTS_ROOT / "mimic_cxr_dataset",
        cases_dir=cases_dir,
        backend_initial=cases_dir / "cxr_case_bundles_initial_subset.jsonl",
        encounter_initial=cases_dir / "encounter_start_initial_subset.jsonl",
        output_dir=AGENTS_ROOT / "mimic_cxr_dataset" / "outputs" / "encounters",
    )


def _ecg_spec() -> DatasetSpec:
    pack_cases = DATASET_PACK / "cases" / "ecg"
    legacy = AGENTS_ROOT / "mimic_ecg_dataset" / "cases_physician_patient_only"
    if (pack_cases / "ecg_case_bundles_initial_subset.jsonl").is_file():
        cases_dir = pack_cases
    else:
        cases_dir = legacy
    return DatasetSpec(
        name="ecg",
        modality="ecg",
        expected_specialty="cardiology",
        dataset_dir=AGENTS_ROOT / "mimic_ecg_dataset",
        cases_dir=cases_dir,
        backend_initial=cases_dir / "ecg_case_bundles_initial_subset.jsonl",
        encounter_initial=cases_dir / "encounter_start_initial_subset.jsonl",
        output_dir=AGENTS_ROOT / "mimic_ecg_dataset" / "outputs" / "encounters",
    )


ECHO = _echo_spec()
CXR = _cxr_spec()
ECG = _ecg_spec()

DATASETS: dict[str, DatasetSpec] = {"echo": ECHO, "cxr": CXR, "ecg": ECG}

STUDY_SPECS: dict[str, dict[str, str]] = {
    "echo": {
        "study_name": "echocardiogram",
        "order_tool": "order_echo",
        "read_tool": "read_echo",
        "study_noun": "echocardiogram clip",
    },
    "cxr": {
        "study_name": "chest radiograph",
        "order_tool": "order_cxr",
        "read_tool": "read_cxr",
        "study_noun": "chest radiograph images",
    },
    "ecg": {
        "study_name": "electrocardiogram",
        "order_tool": "order_ecg",
        "read_tool": "read_ecg",
        "study_noun": "structured ECG summary from the 12-lead waveform",
    },
}

SPECIALTY_TITLES = {
    "cardiology": "cardiologist",
    "pulmonology": "pulmonologist",
}


def detect_modality(backend: dict[str, Any]) -> Modality:
    schema = str(backend.get("schema_version") or "")
    if backend.get("cxr_encounter") or "cxr" in schema:
        return "cxr"
    if backend.get("ecg_encounter") or "ecg" in schema:
        return "ecg"
    return "echo"


def expected_specialty(backend: dict[str, Any], modality: Modality | None = None) -> Specialty:
    mod = modality or detect_modality(backend)
    if mod == "cxr":
        return "pulmonology"
    return "cardiology"


def study_spec(modality: Modality | str) -> dict[str, str]:
    return STUDY_SPECS[str(modality)]
