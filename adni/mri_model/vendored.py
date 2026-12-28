"""Paths of the vendored Qiu et al. 2022 files and loaders for their code.

The files are loaded by path so that ``models.py`` (which imports torch) is
read only when the model actually runs.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType


VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "qiu2022"
QIU_COMMIT = "e68d9b651e4200f56b5970458be417df82167a7b"
QIU_REPOSITORY = "https://github.com/vkola-lab/ncomms2022"

PIPELINE_SH = VENDOR_DIR / "pipeline.sh"
BIAS_FIELD_SH = VENDOR_DIR / "biasFieldCorrection.sh"
MODELS_PY = VENDOR_DIR / "models.py"
TASK_CONFIG = VENDOR_DIR / "task_config.json"
NORMALIZE_PY = VENDOR_DIR / "nifti_to_numpy_normalize.py"

# SHA-256 of the files copied unchanged (see VENDORED.md).
UNCHANGED_FILE_SHA256 = {
    "pipeline.sh": "3300e64d20bfd52d512b82a114556635d7795b85e21d378d956cc38cbee9a7ec",
    "biasFieldCorrection.sh": "43a9db733956fa6322803d8c518923d97fb9a049771fd1c58693a449df8dd9ce",
    "models.py": "062ef44c2841f0df3f6bc604d739c0a3a3dc010dc5e76c8d417fdee9064c8520",
    "task_config.json": "8372b5b41c470bb52812b4889517ee2d4a13efb0163f44d7ddb8a0b31d80b5e1",
    "LICENSE": "8fecc85d340a47cae128095ff44893b89dce9633de0e2bc685f96e57bc4cb963",
}

FOLD_MODEL_NAME = "CNN_baseline_new_cross{fold}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def check_vendored_files() -> None:
    """Refuse to run if a vendored file was edited."""

    for name, expected in UNCHANGED_FILE_SHA256.items():
        actual = sha256_file(VENDOR_DIR / name)

        if actual != expected:
            raise RuntimeError(
                f"Vendored file {name} differs from commit {QIU_COMMIT[:7]}."
            )


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize():
    """The authors' normalize(data): divide by the mean, clip to [0, 8]."""

    return load_module(NORMALIZE_PY, "qiu2022_normalize").normalize
