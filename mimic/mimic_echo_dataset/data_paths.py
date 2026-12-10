"""Where the dataset builders read PhysioNet data and write the case pack.

Every path can be set with an environment variable:

  PHYSIONET_ROOT          PhysioNet download root (the folder holding mimiciv/, mimic-iv-note/,
                          mimic-iv-echo/, mimic-cxr/, mimic-iv-ecg/ and the MIMICEchoQA extension).
                          Default: ./physionet.org/files
  ENCOUNTER_DATASET_ROOT  Case pack the encounter runner reads (same variable as encounter_core).
                          Finished cases go to <root>/cases/<modality>/, intermediate files the
                          builders need to <root>/work/<modality>/. Default: ~/MIMIC_Datasets
  MIMIC_HOSP_ROOT, MIMIC_NOTE_ROOT, MIMIC_ECHO_ROOT, ECHOQA_EXT_ROOT, MIMIC_CXR_ROOT,
  MIMIC_ECG_ROOT          override one source folder.

These files are MIMIC-derived: keep them outside the code repository.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default).expanduser()


PHYSIONET_ROOT = _env_path("PHYSIONET_ROOT", Path("physionet.org/files"))
MIMIC_HOSP = _env_path("MIMIC_HOSP_ROOT", PHYSIONET_ROOT / "mimiciv" / "3.1" / "hosp")
MIMIC_NOTE = _env_path("MIMIC_NOTE_ROOT", PHYSIONET_ROOT / "mimic-iv-note" / "2.2" / "note")
MIMIC_ECHO_ROOT = _env_path("MIMIC_ECHO_ROOT", PHYSIONET_ROOT / "mimic-iv-echo" / "0.1")
ECHOQA_EXT_ROOT = _env_path(
    "ECHOQA_EXT_ROOT",
    PHYSIONET_ROOT / "mimic-iv-echo-ext-mimicechoqa-a-benchmark-dataset-for-"
    "echocardiogram-based-visual-question-answering-1.0.0",
)
MIMIC_CXR_ROOT = _env_path("MIMIC_CXR_ROOT", PHYSIONET_ROOT / "mimic-cxr" / "2.1.0")
MIMIC_ECG_ROOT = _env_path("MIMIC_ECG_ROOT", PHYSIONET_ROOT / "mimic-iv-ecg" / "1.0")

DATASET_PACK = _env_path("ENCOUNTER_DATASET_ROOT", Path.home() / "MIMIC_Datasets")


def cases_dir(modality: str) -> Path:
    """Finished cases for one modality, read by the encounter runner."""
    return DATASET_PACK / "cases" / modality


def work_dir(modality: str) -> Path:
    """Intermediate builder files for one modality (cohort tables, candidate pools)."""
    return DATASET_PACK / "work" / modality
