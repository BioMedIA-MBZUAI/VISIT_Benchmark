"""Filesystem and inference configuration.

Every path can be set with an environment variable; the defaults assume the
layout described in README.md (data/, models/ and outputs/ next to this package).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Cohort metadata CSVs and the CancerVerse CT folders (CancerVerse_<cancer>/<case>/ct.nii.gz).
DATA_ROOT = Path(os.getenv("CANCER_DATA_ROOT", str(PROJECT_ROOT / "data")))
# nnU-Net model folders.
MODEL_ROOT = Path(os.getenv("CANCER_MODEL_ROOT", str(PROJECT_ROOT / "models")))

# Qwen3.8-27B served by vLLM (OpenAI-compatible endpoint).
LOCAL_QWEN_MODEL = os.getenv("QWEN_MODEL", "Qwen/Qwen3.8-27B")
LOCAL_QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8123/v1")


@dataclass(frozen=True)
class Settings:
    # Each cancer has its original metadata CSV and a v2 CSV. Cases are the
    # original rows, in order, followed by the v2 rows not in the original
    # (the "additions"). For kidney and pancreas v2 is a superset of the
    # original; liver v2 is mostly new cases and drops 41 original ones, which
    # stay in the cohort.
    metadata_csv: Path = DATA_ROOT / "initial_liver_dataset_metadata.csv"
    metadata_v2_csv: Path = DATA_ROOT / "initial_liver_dataset_metadata_v2.csv"
    cancerverse_root: Path = DATA_ROOT / "CancerVerse_liver"
    kidney_metadata_csv: Path = DATA_ROOT / "initial_kidney_dataset_metadata.csv"
    kidney_metadata_v2_csv: Path = DATA_ROOT / "initial_kidney_dataset_metadata_v2.csv"
    kidney_cancerverse_root: Path = DATA_ROOT / "CancerVerse_kidney"
    pancreas_metadata_csv: Path = DATA_ROOT / "initial_pancreas_dataset_metadata.csv"
    pancreas_metadata_v2_csv: Path = DATA_ROOT / "initial_pancreas_dataset_metadata_v2.csv"
    pancreas_cancerverse_root: Path = DATA_ROOT / "CancerVerse_pancreas"
    # nnU-Net ResEnc-L organ model and the ResEnc-M lesion model (liver, kidney, pancreas).
    organ_model_dir: Path = (
        MODEL_ROOT / "nnUNetTrainer__nnUNetPlannerResEncL_torchres_isotropic__3d_fullres"
    )
    tumor_model_dir: Path = MODEL_ROOT / "nnUnet_resencM_trained_lesion_3_organs"
    output_dir: Path = Path(os.getenv("CANCER_OUTPUT_DIR", str(PROJECT_ROOT / "outputs")))
    # Conda env that runs the nnU-Net, TotalSegmentator and NV-Reason-CT workers.
    conda_env: str = os.getenv("CANCER_NNUNET_CONDA_ENV", "cancerverse")
    nnunet_device: str = os.getenv("CANCER_NNUNET_DEVICE", "cuda")
    llm_model: str = LOCAL_QWEN_MODEL
    llm_base_url: str = LOCAL_QWEN_BASE_URL


SETTINGS = Settings()
