"""The second skull strip (pipeline.sh step 7) by variant.

Only step 7 changes (mri_model/preprocess.sh); every other step is the
authors' pipeline.sh. Variants:

- ``bet_B``: ``bet -B -f <f> -g <g> -m`` (bias field and neck cleanup) in place
  of ``bet -R``, used for its mask only: -B works on a bias-corrected copy, so
  the brain image is ``T1_MNI.nii`` masked with the -B mask (the authors'
  intensities). bet's variations (-R, -S, -B, -Z, -F, -A) are mutually
  exclusive, so -B replaces -R rather than adding to it.
- ``mnimask``: the authors' ``bet -R -f <f> -g <g>`` (with -m), then the
  stripped image and its mask are masked with FSL's dilated MNI brain mask
  (``MNI152_T1_1mm_brain_mask_dil``). Step 7 runs on the head already
  registered to MNI152_T1_1mm_brain, so the mask is in the same space; the
  grids are checked before a run.

Each case writes to ``<out>/<case_id>/<variant>_f<f>/`` (``_g<g>`` added
when g is not 0); ``<out>/attempt_0/`` holds the QC sheet, the QC check and
the run summaries. The rule (fixed -f per variant, no -f retries, the
primary variant set by hand after blind QC, fallback to the other variant)
is in config/mri_thresholds.json "preprocessing".
Pure helpers only: nothing here needs FSL, numpy or torch.
"""

from __future__ import annotations

import gzip
import json
import struct
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from mri_model.vendored import sha256_file
from adni_agent.mri_model import RULE_VERSION, VARIANTS, rule_config

PREPROCESS_SH = Path(__file__).resolve().parent / "preprocess.sh"
STEP7_COMMANDS = {
    "bet_B": (
        "bet T1_MNI.nii T1_MNI_brain.nii -B -f <f> -g <g> -m; "
        "fslmaths T1_MNI.nii -mas T1_MNI_brain_mask T1_MNI_brain.nii"
    ),
    "mnimask": (
        "bet T1_MNI.nii T1_MNI_brain.nii -R -f <f> -g <g> -m; "
        "fslmaths <brain and mask> -mas MNI152_T1_1mm_brain_mask_dil"
    ),
}
MNI_REFERENCE = "data/standard/MNI152_T1_1mm_brain.nii.gz"
MNI_MASK_DIL = "data/standard/MNI152_T1_1mm_brain_mask_dil.nii.gz"
RESULT_FILE = "result.json"
QC_PNG = "qc.png"
PREPROCESSED = "preprocessed.nii.gz"
# A neutral title: no case ID, variant or -f, so the image can be shown blind.
NEUTRAL_TITLE = "final skull-stripped MNI volume, red = MNI152 brain outline"
# FSL conda packages whose versions are recorded (FSL 6.0.6+ has no
# etc/fslversion file in a minimal install).
FSL_PACKAGES = (
    "fsl-base", "fsl-bet2", "fsl-flirt", "fsl-fast4", "fsl-avwutils",
    "fsl-misc_scripts", "fsl-data_standard",
)
# Parameters that must match for --resume to reuse an attempt folder.
MATCH_KEYS = ("rule_version", "variant", "attempt", "setting", "step7_f", "step7_g",
              "pipeline_sha256", "fsl")


def _number(value: Any) -> Decimal:
    try:
        return Decimal(str(value).strip())
    except InvalidOperation as error:
        raise ValueError(f"not a number: {value!r}") from error


def canonical(value: Any) -> str:
    """A bet value as text, without trailing zeros: 0.30 -> '0.3', 0 -> '0.0'."""

    text = format(_number(value).normalize(), "f")
    return text if "." in text else f"{text}.0"


def setting_folder_name(variant: str, step7_f: Any, step7_g: Any) -> str:
    name = f"{variant}_f{canonical(step7_f)}"
    return name if _number(step7_g) == 0 else f"{name}_g{canonical(step7_g)}"


def attempt_dir(out_dir: Path, case_id: str, variant: str, step7_f: Any, step7_g: Any) -> Path:
    return Path(out_dir) / case_id / setting_folder_name(variant, step7_f, step7_g)


def sheet_dir(out_dir: Path, attempt: int) -> Path:
    """Attempt-level files: qc_review.csv, run_summary.json, qc/."""

    return Path(out_dir) / f"attempt_{attempt}"


def variant_rule(config: dict[str, Any], variant: str) -> dict[str, Any]:
    """The setting of one variant (fixed -f, -g 0, no retries).

    The config must hold the fixed rule (adni_agent/mri_model.rule_config); no
    argument can change -f or add a retry. "rule_version" "v3" is the tag result
    files record.
    """

    block = rule_config(config)

    if variant not in VARIANTS:
        raise ValueError(f"Unknown strip variant {variant!r}; use one of {', '.join(VARIANTS)}.")

    return {
        "rule_version": RULE_VERSION,
        "variant": variant,
        "first_pass": {
            "stage": "first_pass",
            "step7_f": canonical(block["f"][variant]),
            "step7_g": canonical(block["g"]),
        },
        "retries": {"fail_tissue": [], "fail_cut": []},
        "max_retries": 0,
    }


# --- NIfTI header (stdlib) -----------------------------------------------------

def nifti_grid(path: Path) -> dict[str, Any]:
    """Dimensions, voxel sizes and sform of a NIfTI-1 file (.nii or .nii.gz)."""

    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(path, "rb") as handle:
        header = handle.read(348)

    if len(header) < 348:
        raise ValueError("NIfTI header too short.")

    for order in ("<", ">"):
        if struct.unpack(order + "i", header[:4])[0] == 348:
            break
    else:
        raise ValueError("Not a NIfTI-1 header.")

    dim = struct.unpack(order + "8h", header[40:56])
    pixdim = struct.unpack(order + "8f", header[76:108])
    sform_code = struct.unpack(order + "h", header[254:256])[0]
    srow = [list(struct.unpack(order + "4f", header[offset:offset + 16])) for offset in (280, 296, 312)]
    return {
        "dim": list(dim[1:1 + dim[0]]),
        "pixdim": [round(value, 6) for value in pixdim[1:1 + dim[0]]],
        "sform_code": sform_code,
        "srow": [[round(value, 6) for value in row] for row in srow],
    }


def same_grid(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Same 3D grid: dimensions, voxel sizes and sform (the mask may be 3D only)."""

    return (
        first["dim"][:3] == second["dim"][:3]
        and first["pixdim"][:3] == second["pixdim"][:3]
        and first["sform_code"] == second["sform_code"]
        and first["srow"] == second["srow"]
    )


def check_mask_grid(fsl_dir: Path) -> None:
    """The dilated MNI mask must be on the grid of the registration reference."""

    reference = Path(fsl_dir) / MNI_REFERENCE
    mask = Path(fsl_dir) / MNI_MASK_DIL

    for path in (reference, mask):
        if not path.is_file():
            raise ValueError(f"FSL file not found: {path}")

    if not same_grid(nifti_grid(reference), nifti_grid(mask)):
        raise ValueError(
            "MNI152_T1_1mm_brain_mask_dil is not on the grid of MNI152_T1_1mm_brain "
            "(dimensions, voxel size or sform differ); the mnimask variant cannot run."
        )


# --- FSL version ---------------------------------------------------------------

def fsl_version_record(fsl_dir: Path) -> dict[str, Any]:
    """etc/fslversion (if any), the FSL conda package versions, and the bet script's hash."""

    fsl_dir = Path(fsl_dir)
    version_file = fsl_dir / "etc" / "fslversion"
    packages: dict[str, str] = {}

    for path in sorted((fsl_dir / "conda-meta").glob("fsl-*.json")):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        if meta.get("name") in FSL_PACKAGES:
            packages[meta["name"]] = str(meta.get("version"))

    bet = fsl_dir / "bin" / "bet"
    return {
        "fslversion_file": version_file.read_text().strip() if version_file.is_file() else None,
        "packages": dict(sorted(packages.items())),
        "bet_script_sha256": sha256_file(bet) if bet.is_file() else None,
    }


def parameters_match(stored: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Whether a stored attempt was made with exactly these parameters."""

    preprocessing = stored.get("preprocessing") or {}

    for key in MATCH_KEYS:
        if key in ("step7_f", "step7_g"):
            try:
                if _number(preprocessing.get(key)) != _number(expected[key]):
                    return False
            except ValueError:
                return False
        elif preprocessing.get(key) != expected[key]:
            return False

    return True
