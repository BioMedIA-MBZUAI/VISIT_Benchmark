"""Paths, commit and file hashes of the vendored Zhang et al. 2025 L2C-FNN code.

Nothing here imports the vendored code: it is loaded only inside the
Python 3.8 environment that run_l2c.py runs in.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "zhang2025_l2cfnn"
L2C_REPOSITORY = "https://github.com/ThomasYeoLab/Standalone_Zhang2025_L2CFNN"
L2C_COMMIT = "6f9fed852a552f0634a118f74d3daef5b6afb021"
RELEASED_BUNDLE_ID = "released_6f9fed8"
RELEASED_BUNDLE_DIR = VENDOR_DIR / "predict_only" / "pretrained_model"

# The two files of the released bundle.
BUNDLE_WEIGHTS = "L2C_FNN_weights.pt"
BUNDLE_NORMALISERS = "L2C_FNN_ADNI_param.joblib"
BUNDLE_FILES = (BUNDLE_WEIGHTS, BUNDLE_NORMALISERS)

# SHA-256 of every vendored file, copied unchanged from the commit above
# (LICENSE.md from ThomasYeoLab/CBIG). See VENDORED.md.
VENDORED_FILE_SHA256 = {
    "LICENSE.md": "0e38f0e8b304f13de2ce2911320faaa08ced178e031d3bbebc3e4769762e5f50",
    "config.py": "131f2f34f5be209c29a6a6c5ac6d0404bc47f3c9fab0a5d44b71b5a278feea97",
    "data_processing/__init__.py": "cb75558084168c974d0869ae3de7aa4096db2233a8873d0f3474dda323025729",
    "data_processing/misc.py": "0487d7fe379c17fbfac9c45f7df814868dac0564d7d072f7b90a3695dbd57f87",
    "data_processing/step2_baseline_gen.py": "2d75f6f73978d34f2d91e207a8fd78cd0059bf3c1c2c9a14424ff10cf713b4a1",
    "data_processing/step3_fold_gen.py": "68aadecd6acb62b5104b9aa92fa957d1a9968e74d573288bb00bc27a39660d50",
    "data_processing/step4_frog_gen.py": "c5cb568aeaee26112e36b5327d3cc692371104644dd6def65d207ad726a749e8",
    "data_processing/step5_gauss_data_process.py": "d8571be61c9597b0ecbebc6219cccbbe0d0fc11bc03f1ed68efdab25acdb6dd2",
    "models/L2C_FNN/dataset.py": "1c955507177755e761fddf91e761f75ad7511f7e9f665a6d4eca779a58ed5878",
    "models/L2C_FNN/evaluation.py": "dbd87859f8c62427350aee390c68cf830df045efc9f110ae2a03a94eee1ca999",
    "models/L2C_FNN/misc.py": "8ecafed63d64ec83c08ff086280429a02f291d17a69924fb24e16f222851e5c3",
    "models/L2C_FNN/model_config.py": "f28eaeddd9fd95153f92f46035c855683e3f8c6351b015974e0f0a87030ccef9",
    "models/L2C_FNN/models.py": "60e4d16cdfb9e25b5c834a658fd9c174c768cf8118f54e7636cb65a1e7b37f01",
    "models/L2C_FNN/predict_only_evaluation.py": "c1c8eb484f8753a9b9674200d3d39e1f0e4c60373989804663aa22c94b5cc725",
    "models/__init__.py": "cb75558084168c974d0869ae3de7aa4096db2233a8873d0f3474dda323025729",
    "predict_only/pretrained_model/L2C_FNN_ADNI_param.joblib": "401c8c4db3bf054d63a8758be5c5fd51090a4c49dad2edc54f1fdfc87d17028a",
    "predict_only/pretrained_model/L2C_FNN_weights.pt": "4d1d8089cc3e142cb7fbf2cd55f7f39154e56f052951ece6ef6616c74643b0a9",
    "utils/MAUC.py": "88bcb03fb3cc80ffcd06c8694176d69f42ed517433c06f143993561b73556e31",
    "utils/__init__.py": "cb75558084168c974d0869ae3de7aa4096db2233a8873d0f3474dda323025729",
    "utils/evalOneSubmission.py": "c0bfdc9fcb863ba1b65d8c46fa180e44ed3bcb723de2acd618b259b2a1649b9b",
    "utils/evalOneSubmissionIndiMetric.py": "1465c4688a499d392b71fbc414bb4a885c79f70d6f993e910cb1299d9716ac32",
}

# Not in git (*.pt, *.joblib are ignored): checked only when present.
UNTRACKED_FILES = frozenset(
    f"predict_only/pretrained_model/{name}" for name in BUNDLE_FILES
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def check_vendored_files(include_bundle: bool = True) -> None:
    """Refuse to run if a vendored file is missing or was edited."""

    for name, expected in VENDORED_FILE_SHA256.items():
        if name in UNTRACKED_FILES and not include_bundle:
            continue

        path = VENDOR_DIR / name

        if not path.is_file():
            raise RuntimeError(f"Vendored file {name} is missing.")

        if sha256_file(path) != expected:
            raise RuntimeError(
                f"Vendored file {name} differs from commit {L2C_COMMIT[:7]}."
            )


def bundle_hashes(bundle_dir: Path) -> dict[str, str]:
    """SHA-256 of the two files of a bundle, by file name."""

    return {name: sha256_file(Path(bundle_dir) / name) for name in BUNDLE_FILES}
