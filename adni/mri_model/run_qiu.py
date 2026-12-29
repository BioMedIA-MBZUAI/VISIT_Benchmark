#!/usr/bin/env python3
"""Preprocess each downloaded index scan and run the Qiu et al. 2022 MRI model.

The image is the original acquisition of the case's index scan
(``original_image_id`` from ``download_lists.py download-list``); result files record it,
the index scan's own image ID and the match method.

Per case, in this order, as in vkola-lab/ncomms2022 except for the second
skull strip:

1. DICOM -> NIfTI with dcm2niix when the download is DICOM.
2. ``mri_model/preprocess.sh``: the authors' ``pipeline.sh`` (fslreorient2std,
   robustfov, fslmaths -roi, bet -R, flirt to MNI152_T1_1mm_brain, apply to
   the head, flirt again) with only the second skull strip (step 7) replaced
   by one of two variants (``--strip-variant``, see ``skull_strip.py``):
   ``bet_B`` or ``mnimask``, each at its fixed -f from config/mri_thresholds.json
   ("preprocessing"), with no retries.
3. ``biasFieldCorrection.sh`` (vendored unchanged): fast -B.
4. .npy: ``data / np.mean(data)``, clipped to [0, 8] (the authors'
   ``normalize``), shape 182 x 218 x 182.
5. The five CNN_baseline_new_cross{0..4} models (backbone + COG head; the ADD
   head is not used), eval mode, no augmentation, fixed seed, deterministic
   torch settings. The case's score is the mean COG score over the folds.

Each case writes to its own folder, ``<out>/<case_id>/<variant>_f<F>/``
(result.json, qc.png with a neutral title, preprocessed.nii.gz);
``<out>/attempt_0/`` holds the QC sheet (``qc_review.csv``: case_id and an
empty qc column to fill in with pass / fail_tissue / fail_cut / fail_other),
case-named copies of the QC images and the run summaries. An
existing case folder stops the run unless ``--resume`` is given, and is
reused only when its recorded parameters match. ``--preprocess-only`` runs
preprocessing and the QC image but not the model; a later run without it
(with ``--resume``) scores the stored preprocessed volume. A failure on one scan is recorded and the
run continues. Only counts are printed; no score, label, RID or image ID.

QC is blind to the diagnosis: QC images have a neutral title, and
qc_review.csv has only case_id and qc, sorted by case ID.

``--gold-dir`` is used only for the counts in the printed summary.

Examples:
    python -m mri_model.run_qiu --strip-variant mnimask --preprocess-only \\
        --download-list $ADNI_WORK_DIR/mri/download_list.csv --image-dir $ADNI_WORK_DIR/mri/raw \\
        --out-dir $ADNI_WORK_DIR/mri/qiu_mnimask --qiu-repo $QIU_REPO --thresholds config/mri_thresholds.json
    python -m mri_model.run_qiu ... --strip-variant mnimask --resume   # after QC: score the rated scans
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mri_model.download_lists import DOWNLOAD_COLUMNS, METHODS, normalize_id
from mri_model.vendored import (
    BIAS_FIELD_SH,
    FOLD_MODEL_NAME,
    MODELS_PY,
    QIU_COMMIT,
    TASK_CONFIG,
    check_vendored_files,
    load_module,
    normalize as vendored_normalize,
    sha256_file,
)
from mri_model.skull_strip import (
    NEUTRAL_TITLE,
    PREPROCESS_SH,
    PREPROCESSED,
    QC_PNG,
    RESULT_FILE,
    RULE_VERSION,
    STEP7_COMMANDS,
    VARIANTS,
    attempt_dir,
    check_mask_grid,
    fsl_version_record,
    parameters_match,
    setting_folder_name,
    sheet_dir,
    variant_rule,
)
from adni_agent.session import load_gold
from adni_agent.mri_model import (
    FIRST_PASS,
    FOLDS,
    QC_COLUMNS,
    QC_SHEET_NAME,
    label_nc_mci_de,
    load_threshold_config,
    threshold_record,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHAPE = (182, 218, 182)
SEED = 1000  # The authors' seed (main.py, demo_inference.py).
MNI_BRAIN = "data/standard/MNI152_T1_1mm_brain.nii.gz"

# Steps, in order; a failure records the step it happened in.
STEP_LOCATE = "locate_image"
STEP_DCM2NIIX = "dcm2niix"
STEP_PIPELINE = "pipeline.sh"
STEP_BIAS_FIELD = "biasFieldCorrection.sh"
STEP_NUMPY = "to_numpy"
STEP_MODEL = "model"
STEP_QC_IMAGE = "qc_image"

NIFTI_NAME = re.compile(r"_I(\d+)\.nii(\.gz)?$", re.IGNORECASE)
IMAGE_DIRECTORY = re.compile(r"^I(\d+)$", re.IGNORECASE)


class StepError(RuntimeError):
    """A preprocessing or model step failed."""

    def __init__(self, step: str, message: str) -> None:
        super().__init__(message)
        self.step = step


# --- finding the downloaded scan ---------------------------------------------

def build_image_index(image_dir: Path) -> dict[str, list[Path]]:
    """image ID -> candidate paths in an IDA download folder.

    NIfTI downloads end in ``_I<image ID>.nii`` (or .nii.gz); DICOM downloads
    sit in a folder named ``I<image ID>``.
    """

    index: dict[str, list[Path]] = {}

    for root, directories, files in os.walk(image_dir):
        for name in directories:
            match = IMAGE_DIRECTORY.match(name)

            if match:
                index.setdefault(match.group(1), []).append(Path(root) / name)

        for name in files:
            match = NIFTI_NAME.search(name)

            if match:
                index.setdefault(match.group(1), []).append(Path(root) / name)

    return index


def locate_scan(index: dict[str, list[Path]], image_id: Any) -> Path | None:
    """The one downloaded file or DICOM folder for an image ID."""

    key = str(image_id).strip()
    key = key[1:] if key[:1] in {"I", "i"} else key
    candidates = index.get(key, [])

    if not candidates:
        return None

    files = [path for path in candidates if path.is_file()]

    if len(files) == 1:
        return files[0]

    if len(files) > 1:
        raise StepError(STEP_LOCATE, f"{len(files)} NIfTI files for one image ID.")

    if len(candidates) > 1:
        raise StepError(STEP_LOCATE, f"{len(candidates)} folders for one image ID.")

    folder = candidates[0]
    niftis = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz"))
    )

    if len(niftis) == 1:
        return niftis[0]

    if len(niftis) > 1:
        raise StepError(STEP_LOCATE, f"{len(niftis)} NIfTI files in one image folder.")

    return folder


# --- the backend: what needs FSL, dcm2niix, numpy, nibabel, torch -----------

class Backend(Protocol):
    def preprocess_variant(self, case_id: str, source: Path, work: Path, variant: str, step7_f: str, step7_g: str) -> Path: ...
    def to_numpy(self, nifti: Path, npy: Path) -> tuple[int, ...]: ...
    def score(self, npy: Path) -> list[float]: ...
    def qc_image(self, nifti: Path, png: Path) -> None: ...
    def checkpoints(self) -> list[dict[str, Any]]: ...
    def versions(self) -> dict[str, Any]: ...


def check_no_whitespace(*paths: Path) -> None:
    """The authors' scripts do not quote their arguments."""

    for path in paths:
        if any(character.isspace() for character in str(path)):
            raise StepError(
                STEP_PIPELINE,
                "The work folder path contains whitespace; pipeline.sh cannot "
                "handle that. Use an --out-dir without spaces.",
            )


Runner = Callable[..., subprocess.CompletedProcess]


class FSLPreprocessor:
    """dcm2niix + preprocess.sh (derived from the vendored pipeline.sh) and biasFieldCorrection.sh."""

    def __init__(self, fsl_dir: Path, run: Runner = subprocess.run, dcm2niix: str = "dcm2niix") -> None:
        self.fsl_dir = Path(fsl_dir)
        self.run = run
        self.dcm2niix = dcm2niix

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["FSLDIR"] = str(self.fsl_dir)
        env["FSLOUTPUTTYPE"] = "NIFTI"
        env["PATH"] = f"{self.fsl_dir / 'bin'}{os.pathsep}{env.get('PATH', '')}"
        return env

    def _call(self, step: str, command: list[str]) -> None:
        completed = self.run(command, capture_output=True, text=True, env=self._env())

        if completed.returncode != 0:
            raise StepError(step, f"exit code {completed.returncode}")

    def to_nifti(self, case_id: str, source: Path, raw: Path) -> Path:
        """Put the scan at <raw>/<case_id>.nii, uncompressed."""

        raw.mkdir(parents=True, exist_ok=True)
        target = raw / f"{case_id}.nii"

        if source.is_file() and source.name.lower().endswith(".nii.gz"):
            with gzip.open(source, "rb") as compressed, target.open("wb") as handle:
                shutil.copyfileobj(compressed, handle)
            return target

        if source.is_file() and source.name.lower().endswith(".nii"):
            shutil.copyfile(source, target)
            return target

        if not source.is_dir():
            raise StepError(STEP_LOCATE, "The download is neither NIfTI nor a DICOM folder.")

        converted = raw / "dcm2niix"
        converted.mkdir(exist_ok=True)
        self._call(
            STEP_DCM2NIIX,
            [self.dcm2niix, "-z", "n", "-b", "n", "-f", case_id, "-o", str(converted), str(source)],
        )
        outputs = sorted(converted.glob("*.nii"))

        if len(outputs) != 1:
            raise StepError(STEP_DCM2NIIX, f"dcm2niix wrote {len(outputs)} NIfTI files.")

        shutil.move(str(outputs[0]), target)
        return target

    def preprocess(
        self, case_id: str, source: Path, work: Path, step7_f: str, step7_g: str,
        script: Path = PREPROCESS_SH, extra: tuple[str, ...] = (),
    ) -> Path:
        """preprocess.sh (the variant as extra) and fast -B."""

        check_no_whitespace(work)
        nifti = self.to_nifti(case_id, source, work / "raw")
        name = nifti.name
        root = work / "pipeline"
        (root / "tmp").mkdir(parents=True, exist_ok=True)
        (root / "scans").mkdir(parents=True, exist_ok=True)

        # preprocess.sh <dir> <name> <root> <step7 f> <step7 g> <variant>
        self._call(
            STEP_PIPELINE,
            ["bash", str(script), str(nifti.parent), name, str(root), step7_f, step7_g, *extra],
        )
        registered = root / "scans" / name

        # pipeline.sh does not stop on a failing command, so check its output.
        if not registered.is_file() or registered.stat().st_size == 0:
            raise StepError(STEP_PIPELINE, "preprocess.sh wrote no output scan.")

        # biasFieldCorrection.sh <dir> <name> <out dir/> <tmp dir/>; both
        # folders need the trailing slash the authors' caller gives them.
        corrected_dir = work / "scans_uniform"
        bias_tmp = work / "bias_tmp"
        corrected_dir.mkdir(exist_ok=True)
        bias_tmp.mkdir(exist_ok=True)
        self._call(
            STEP_BIAS_FIELD,
            ["bash", str(BIAS_FIELD_SH), str(root / "scans"), name,
             f"{corrected_dir}{os.sep}", f"{bias_tmp}{os.sep}"],
        )
        corrected = corrected_dir / name

        if not corrected.is_file() or corrected.stat().st_size == 0:
            raise StepError(STEP_BIAS_FIELD, "fast -B wrote no restored scan.")

        return corrected

    def fsl_version(self) -> str | None:
        path = self.fsl_dir / "etc" / "fslversion"
        return path.read_text().strip() if path.is_file() else None

    def dcm2niix_version(self) -> str | None:
        try:
            completed = self.run([self.dcm2niix, "-v"], capture_output=True, text=True)
        except OSError:
            return None

        text = f"{completed.stdout}\n{completed.stderr}"
        match = re.search(r"v\d+\.\d+\.\d+\S*", text)
        return match.group(0) if match else None


class QiuBackend:
    """The real backend: FSL, numpy, nibabel, matplotlib and PyTorch."""

    def __init__(self, qiu_repo: Path, fsl_dir: Path, device: str = "cpu", load_model: bool = True) -> None:
        if not load_model:
            # --preprocess-only: FSL, numpy, nibabel and matplotlib; no torch, no checkpoints.
            import numpy as np

            self.np, self.torch = np, None
            self.fsl = FSLPreprocessor(fsl_dir)
            self.fsl_dir = Path(fsl_dir)
            self.device = device
            self.normalize = vendored_normalize()
            self.folds, self._checkpoints = [], []
            return

        # Must be set before CUDA initialises for deterministic cuBLAS.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import random

        import numpy as np
        import torch

        self.np = np
        self.torch = torch
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

        self.fsl = FSLPreprocessor(fsl_dir)
        self.fsl_dir = Path(fsl_dir)
        self.device = torch.device(device)
        self.normalize = vendored_normalize()
        models = load_module(MODELS_PY, "qiu2022_models")
        task_config = json.loads(TASK_CONFIG.read_text())
        self.folds: list[tuple[Any, Any]] = []
        self._checkpoints: list[dict[str, Any]] = []

        for fold in range(FOLDS):
            folder = Path(qiu_repo) / "checkpoint_dir" / FOLD_MODEL_NAME.format(fold=fold)
            # As the authors' loadWeights: the first match of each glob.
            backbone_file = sorted(folder.glob("backbone*.pth"))[0]
            cog_file = sorted(folder.glob("COG*.pth"))[0]
            backbone = models._CNN_Bone(task_config["backbone"])
            head = models.MLP(backbone.size, task_config["COG"])
            self._load(backbone, backbone_file)
            self._load(head, cog_file)
            backbone.to(self.device).eval()
            head.to(self.device).eval()
            self.folds.append((backbone, head))
            self._checkpoints.append(
                {
                    "fold": fold,
                    "backbone": f"{folder.name}/{backbone_file.name}",
                    "backbone_sha256": sha256_file(backbone_file),
                    "cog": f"{folder.name}/{cog_file.name}",
                    "cog_sha256": sha256_file(cog_file),
                }
            )

    def _load(self, module: Any, path: Path) -> None:
        weights = self.torch.load(path, map_location=self.device)

        try:
            module.load_state_dict(weights)
        except RuntimeError:
            # The authors' remove_module (utils.py): drop a "module." prefix.
            module.load_state_dict(
                {(key[7:] if "module" in key else key): value for key, value in weights.items()}
            )

    def preprocess_variant(self, case_id: str, source: Path, work: Path, variant: str, step7_f: str, step7_g: str) -> Path:
        return self.fsl.preprocess(case_id, source, work, step7_f, step7_g, script=PREPROCESS_SH, extra=(variant,))

    def fsl_record(self) -> dict[str, Any]:
        return fsl_version_record(self.fsl_dir)

    def mask_stats(self, nifti: Path) -> dict[str, Any]:
        """Voxel count and hash of the brain mask (final volume > 0)."""

        import nibabel as nib

        mask = self.np.asanyarray(nib.load(str(nifti)).dataobj) > 0
        digest = hashlib.sha256(str(mask.shape).encode() + self.np.packbits(mask).tobytes()).hexdigest()
        return {"voxels": int(mask.sum()), "sha256": digest, "definition": "final volume > 0"}

    def to_numpy(self, nifti: Path, npy: Path) -> tuple[int, ...]:
        import nibabel as nib

        # np.asanyarray(img.dataobj) is what the authors' get_data() returned
        # (removed in nibabel 5): the stored values in their stored dtype.
        data = self.np.asanyarray(nib.load(str(nifti)).dataobj)
        data = self.normalize(data)

        if tuple(data.shape) != EXPECTED_SHAPE:
            raise StepError(STEP_NUMPY, f"shape {tuple(data.shape)}, expected {EXPECTED_SHAPE}")

        self.np.save(npy, data)
        return tuple(data.shape)

    def score(self, npy: Path) -> list[float]:
        if not self.folds:
            raise StepError(STEP_MODEL, "The model was not loaded (--preprocess-only).")

        # As the authors' Test_Data and gen_score: float32, channel and batch axes.
        data = self.np.load(npy).astype(self.np.float32)
        tensor = self.torch.from_numpy(data)[None, None].to(self.device)
        scores = []

        with self.torch.no_grad():
            for backbone, head in self.folds:
                output = head(backbone(tensor)).data.cpu().squeeze().numpy()
                scores.append(float(output))

        return scores

    def qc_image(self, nifti: Path, png: Path, title: str | None = None) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import nibabel as nib

        volume = self.np.asanyarray(nib.load(str(nifti)).dataobj)
        template = self.np.asanyarray(nib.load(str(self.fsl_dir / MNI_BRAIN)).dataobj)
        x, y, z = (size // 2 for size in volume.shape)
        views = [
            ("sagittal", volume[x, :, :], template[x, :, :]),
            ("coronal", volume[:, y, :], template[:, y, :]),
            ("axial", volume[:, :, z], template[:, :, z]),
        ]
        figure, axes = plt.subplots(1, 3, figsize=(12, 4.5))

        for axis, (title, image, outline) in zip(axes, views):
            axis.imshow(image.T, cmap="gray", origin="lower")
            axis.contour((outline > 0).T.astype(float), levels=[0.5], colors="red", linewidths=0.6)
            axis.set_title(title)
            axis.axis("off")

        if title is None:
            figure.suptitle(f"{png.stem}: final skull-stripped MNI volume, red = MNI152 brain outline")
        else:  # Runs pass a neutral title, so the image can be shown blind.
            figure.suptitle(title)

        figure.tight_layout()
        figure.savefig(png, dpi=110)
        plt.close(figure)

    def checkpoints(self) -> list[dict[str, Any]]:
        return list(self._checkpoints)

    def versions(self) -> dict[str, Any]:
        import nibabel

        return {
            "fsl": self.fsl.fsl_version(),
            "dcm2niix": self.fsl.dcm2niix_version(),
            "python": platform.python_version(),
            "torch": self.torch.__version__ if self.torch is not None else None,
            "numpy": self.np.__version__,
            "nibabel": nibabel.__version__,
            "device": str(self.device),
            "deterministic_algorithms": True,
            "seed": SEED,
        }


# --- the run -----------------------------------------------------------------

def repository_commit() -> str | None:
    try:
        commit = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None

    return f"{commit}-dirty" if dirty else commit


def read_download_list(path: Path) -> list[dict[str, str]]:
    """The list from download_lists.py download-list (original image IDs)."""

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in DOWNLOAD_COLUMNS if column not in (reader.fieldnames or [])]

        if missing:
            raise ValueError(
                f"The download list has no {', '.join(missing)} column; "
                "remake it with python -m mri_model.download_lists download-list."
            )

        rows = list(reader)

    for row in rows:
        if row["method"] not in METHODS:
            raise ValueError("The download list has an unknown match method.")

    return rows


def id_value(value: Any) -> int | str | None:
    """An image ID as stored in result files: int when numeric."""

    text = normalize_id(value)
    return int(text) if text is not None and text.isdigit() else text


def labels_for(score: float, thresholds: dict[str, Any]) -> dict[str, str]:
    return {
        "label_nc_mci_de": label_nc_mci_de(score, thresholds["t_nc"], thresholds["t_de"]),
    }


def write_qc_sheet(path: Path, case_ids: list[str]) -> None:
    """List every processed case with an empty qc column.

    An existing sheet is never overwritten: its rows and any pass/fail
    already entered are kept, and only new cases are added.
    """

    rows: list[list[str]] = []

    if path.is_file():
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = [[row.get("case_id", ""), row.get("qc", "")] for row in csv.DictReader(handle)]

    listed = {row[0] for row in rows}
    rows += [[case_id, ""] for case_id in case_ids if case_id not in listed]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(QC_COLUMNS)
        writer.writerows(rows)


def diagnosis_groups(gold_dir: Path | None, case_ids: list[str]) -> dict[str, str]:
    groups: dict[str, str] = {}

    for case_id in case_ids:
        path = gold_dir / f"{case_id}.json" if gold_dir else None
        gold = load_gold(path) if path is not None and path.is_file() else None
        groups[case_id] = (gold.gold_cognitive_state if gold else None) or "no_gold_diagnosis"

    return groups


def summarize(results: list[dict[str, Any]], groups: dict[str, str], skipped: int) -> dict[str, Any]:
    """Counts and runtimes only; no score, label, RID or image ID."""

    status = Counter(result["preprocessing"]["status"] for result in results)
    failed_by_step = Counter(
        result["preprocessing"]["failed_step"]
        for result in results
        if result["preprocessing"]["status"] == "failed"
    )
    by_group: dict[str, Counter[str]] = {}

    for result in results:
        group = groups.get(result["case_id"], "no_gold_diagnosis")
        by_group.setdefault(group, Counter())[result["preprocessing"]["status"]] += 1

    runtimes = [
        result["runtime_seconds"]
        for result in results
        if result["preprocessing"]["status"] in {"ok", "failed"}
    ]

    return {
        "cases_in_list": len(results) + skipped,
        "already_done_skipped": skipped,
        "processed_ok": status["ok"],
        "failed": status["failed"],
        "failed_by_step": dict(sorted(failed_by_step.items())),
        "missing_image": status["missing_image"],
        "by_match_method": dict(sorted(Counter(str(result.get("match_method")) for result in results).items())),
        "by_diagnosis_group": {group: dict(counts) for group, counts in sorted(by_group.items())},
        "runtime_seconds_per_scan": (
            {
                "mean": round(statistics.mean(runtimes), 1),
                "median": round(statistics.median(runtimes), 1),
                "min": round(min(runtimes), 1),
                "max": round(max(runtimes), 1),
            }
            if runtimes
            else None
        ),
    }


# --- runs: one skull-strip variant of preprocess.sh ---------------------------
#
# Each attempt has its own folder, <out>/<case_id>/<variant>_f<f>/, holding
# result.json, qc.png (neutral title) and preprocessed.nii.gz (the final
# volume the model reads). An existing attempt folder is never overwritten or
# skipped silently: without --resume the run stops before doing anything;
# with --resume a folder is reused only when its recorded parameters (rule,
# variant, attempt, stage, -f, -g, preprocess.sh hash, FSL version) match.
# A model run after --preprocess-only scores the stored preprocessed volume
# (checked by its hash), so the scan that was rated is the scan that is scored.

MODEL_DESCRIPTION = "Qiu et al. 2022 MRI-only model (CNN_baseline_new_cross0-4, COG head)"


def gzip_copy(source: Path, target: Path) -> str:
    """A compressed copy with a fixed gzip header (mtime 0); returns its SHA-256."""

    with source.open("rb") as handle, target.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            shutil.copyfileobj(handle, compressed)

    return sha256_file(target)


def add_scores(result: dict[str, Any], per_fold: list[float], thresholds: dict[str, Any]) -> None:
    if len(per_fold) != FOLDS:
        raise StepError(STEP_MODEL, f"{len(per_fold)} fold scores, expected {FOLDS}.")

    score = round(sum(per_fold) / FOLDS, 3)
    result["cog_score"] = score
    result["cog_score_per_fold"] = [round(value, 6) for value in per_fold]
    result.update(labels_for(score, thresholds))


def clear_scores(result: dict[str, Any]) -> None:
    for key in ("cog_score", "cog_score_per_fold", "label_nc_mci_de"):
        result[key] = None


def process_case(
    entry: dict[str, str],
    backend: Any,
    index: dict[str, list[Path]],
    folder: Path,
    params: dict[str, Any],
    thresholds: dict[str, Any],
    common: dict[str, Any],
    preprocess_only: bool,
) -> dict[str, Any]:
    """One case, one variant, at its single attempt into its own folder; never raises."""

    case_id = entry["case_id"]
    image_id = id_value(entry.get("original_image_id"))
    started = time.monotonic()
    result: dict[str, Any] = {
        "case_id": case_id,
        "index_image_id": id_value(entry.get("index_image_id")),
        "original_image_id": image_id,
        "match_method": entry.get("method"),
        "match_tie_step": entry.get("tie_step") or None,
        "model": MODEL_DESCRIPTION,
        "cog_score": None,
        "cog_score_per_fold": None,
        "label_nc_mci_de": None,
        "thresholds": threshold_record(thresholds),
        "preprocessing": {
            "status": None,
            "failed_step": None,
            "message": None,
            **params,
            "pipeline_script": "mri_model/preprocess.sh",
            "step7_command": STEP7_COMMANDS[params["variant"]],
            "bias_field_correction": "fast -B",
            "normalisation": "data / np.mean(data), clip(0, 8)",
            "preprocess_only": preprocess_only,
            "preprocessed_file": None,
            "preprocessed_sha256": None,
            "qc_image_sha256": None,
        },
        "mask": None,
        **common,
    }
    preprocessing = result["preprocessing"]
    work = folder / "work"
    step = STEP_LOCATE

    try:
        source = locate_scan(index, image_id) if image_id is not None else None

        if source is None:
            preprocessing["status"] = "missing_image"
            return result

        if work.exists():
            shutil.rmtree(work)

        work.mkdir(parents=True)
        step = STEP_PIPELINE
        final = backend.preprocess_variant(
            case_id, source, work, params["variant"], params["step7_f"], params["step7_g"]
        )
        step = STEP_NUMPY
        npy = work / f"{case_id}.npy"
        result["input_shape"] = [1, 1, *backend.to_numpy(final, npy)]
        preprocessing["preprocessed_sha256"] = gzip_copy(final, folder / PREPROCESSED)
        preprocessing["preprocessed_file"] = PREPROCESSED
        step = STEP_QC_IMAGE
        backend.qc_image(final, folder / QC_PNG, title=NEUTRAL_TITLE)
        preprocessing["qc_image_sha256"] = sha256_file(folder / QC_PNG)

        if not preprocess_only:
            step = STEP_MODEL
            add_scores(result, backend.score(npy), thresholds)
            result["model_run"] = {"scored_from": "this run's preprocessed volume",
                                   "preprocessed_sha256": preprocessing["preprocessed_sha256"]}

        preprocessing["status"] = "ok"

        # An aid only; it never fails a case.
        try:
            result["mask"] = backend.mask_stats(final)
        except Exception as error:
            result["mask"] = {"error": f"{type(error).__name__}: {error}"[:200]}
    except Exception as error:  # One scan never stops the run.
        preprocessing["status"] = "failed"
        preprocessing["failed_step"] = getattr(error, "step", step)
        preprocessing["message"] = f"{type(error).__name__}: {error}"[:500]
        clear_scores(result)
    finally:
        result["runtime_seconds"] = round(time.monotonic() - started, 2)

        if work.exists():
            shutil.rmtree(work, ignore_errors=True)

    return result


def preprocessed_intact(folder: Path, stored: dict[str, Any]) -> bool:
    path = folder / PREPROCESSED
    expected = (stored.get("preprocessing") or {}).get("preprocessed_sha256")
    return bool(expected) and path.is_file() and sha256_file(path) == expected


def score_existing(
    stored: dict[str, Any],
    folder: Path,
    backend: Any,
    thresholds: dict[str, Any],
    common: dict[str, Any],
) -> dict[str, Any]:
    """Run the model on an attempt's stored preprocessed volume (after --preprocess-only).

    The hash of the file actually scored is recorded (model_run), so the case
    builder can check it is the volume that was rated. A model failure is
    recorded in model_run; preprocessing stays as it was, and a later
    --resume run tries the scoring again.
    """

    result = json.loads(json.dumps(stored))
    preprocessing = result["preprocessing"]
    work = folder / "work"
    started = time.monotonic()
    step = STEP_NUMPY

    try:
        if work.exists():
            shutil.rmtree(work)

        work.mkdir(parents=True)
        scored_sha = sha256_file(folder / PREPROCESSED)
        npy = work / f"{result['case_id']}.npy"
        backend.to_numpy(folder / PREPROCESSED, npy)
        step = STEP_MODEL
        per_fold = backend.score(npy)
        preprocessing["software_versions_at_preprocessing"] = result.get("software_versions")
        result.update(common)
        result["thresholds"] = threshold_record(thresholds)
        add_scores(result, per_fold, thresholds)
        preprocessing["preprocess_only"] = False
        result["model_run"] = {"scored_from": PREPROCESSED, "preprocessed_sha256": scored_sha,
                               "runtime_seconds": round(time.monotonic() - started, 2)}
    except Exception as error:
        result = json.loads(json.dumps(stored))
        result["model_run"] = {"status": "failed", "failed_step": getattr(error, "step", step),
                               "message": f"{type(error).__name__}: {error}"[:500]}
    finally:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)

    return result


def read_attempt(folder: Path) -> dict[str, Any] | None:
    path = folder / RESULT_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def select_cases(
    entries: list[dict[str, str]],
    rule: dict[str, Any],
) -> list[tuple[dict[str, str], dict[str, Any]]]:
    """Every case at the variant's fixed setting.

    There are no -f retries: each case has one attempt per variant.
    """

    # The one setting of this variant (no retries): its first pass.
    first = {"attempt": 0, "stage": FIRST_PASS,
             "step7_f": rule["first_pass"]["step7_f"], "step7_g": rule["first_pass"]["step7_g"]}
    return [(entry, first) for entry in entries]


def identical_mask_cases(out_dir: Path, case_ids: list[str]) -> int:
    """Cases with two attempt folders (different parameters) whose masks are identical."""

    count = 0

    for case_id in case_ids:
        hashes: dict[str, set[str]] = {}

        for path in sorted((Path(out_dir) / case_id).glob(f"*/{RESULT_FILE}")):
            stored = json.loads(path.read_text(encoding="utf-8"))
            digest = (stored.get("mask") or {}).get("sha256")

            if (stored.get("preprocessing") or {}).get("status") == "ok" and digest:
                hashes.setdefault(digest, set()).add(path.parent.name)

        count += any(len(names) > 1 for names in hashes.values())

    return count


def run_variant(
    download_list: Path,
    image_dir: Path,
    out_dir: Path,
    threshold_config: Path,
    backend: Any,
    variant: str,
    preprocess_only: bool = False,
    resume: bool = False,
    gold_dir: Path | None = None,
) -> dict[str, Any]:
    """One variant on every case, at its fixed setting."""

    thresholds = load_threshold_config(threshold_config)
    rule = variant_rule(thresholds, variant)
    entries = read_download_list(download_list)
    selected = select_cases(entries, rule)
    script_sha = sha256_file(PREPROCESS_SH)
    fsl = backend.fsl_record()
    plans = []

    for entry, setting in selected:
        params = {
            "rule_version": RULE_VERSION, "variant": variant, "attempt": setting["attempt"],
            "setting": setting["stage"], "step7_f": setting["step7_f"], "step7_g": setting["step7_g"],
            "pipeline_sha256": script_sha, "fsl": fsl,
        }
        folder = attempt_dir(out_dir, entry["case_id"], variant, setting["step7_f"], setting["step7_g"])
        plans.append((entry, params, folder))

    existing = [plan for plan in plans if plan[2].exists()]

    if existing and not resume:
        raise ValueError(
            f"{len(existing)} attempt folder(s) already exist in --out-dir; nothing was run. "
            "Pass --resume to reuse those whose recorded parameters match, or use a new --out-dir."
        )

    reusable: dict[Path, dict[str, Any]] = {}
    mismatched = 0

    for _, params, folder in existing:
        stored = read_attempt(folder)

        if stored is None:
            continue  # Interrupted inside this case: it is redone.

        if parameters_match(stored, params):
            reusable[folder] = stored
        else:
            mismatched += 1

    if mismatched:
        raise ValueError(
            f"--resume: {mismatched} attempt folder(s) were made with other parameters (rule, "
            "variant, attempt, -f, -g, preprocess.sh or FSL version); nothing was run."
        )

    def needs_scoring(stored: dict[str, Any]) -> bool:
        return (not preprocess_only and stored["preprocessing"].get("status") == "ok"
                and stored.get("cog_score") is None)

    changed = sum(not preprocessed_intact(folder, stored)
                  for folder, stored in reusable.items() if needs_scoring(stored))

    if changed:
        raise ValueError(
            f"{changed} stored preprocessed volume(s) are missing or changed since they were "
            "made; nothing was run."
        )

    common = {
        "software_versions": backend.versions(),
        "checkpoints": [] if preprocess_only else backend.checkpoints(),
        "qiu_commit": QIU_COMMIT,
        "repository_commit": repository_commit(),
    }
    index = build_image_index(image_dir)
    results: list[dict[str, Any]] = []
    reused = scored = preprocessed = 0

    for entry, params, folder in plans:
        stored = reusable.get(folder)

        if stored is not None and not needs_scoring(stored):
            reused += 1
            continue

        if stored is not None:
            result = score_existing(stored, folder, backend, thresholds, common)
            scored += 1
        else:
            if folder.exists():
                shutil.rmtree(folder)

            folder.mkdir(parents=True)
            result = process_case(entry, backend, index, folder, params, thresholds, common,
                                     preprocess_only)
            preprocessed += 1

        (folder / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        results.append(result)
        status = result["preprocessing"]["status"]
        status += " (model failed)" if (result.get("model_run") or {}).get("status") == "failed" else ""
        print(f"[{len(results) + reused}/{len(plans)}] {status}", flush=True)

    # Attempt-level files cover every case of this variant in --out-dir.
    target = sheet_dir(out_dir, 0)
    (target / "qc").mkdir(parents=True, exist_ok=True)
    folder_name = setting_folder_name(variant, rule["first_pass"]["step7_f"], rule["first_pass"]["step7_g"])
    stored_all = [(path.parent, json.loads(path.read_text(encoding="utf-8")))
                  for path in sorted(Path(out_dir).glob(f"*/{folder_name}/{RESULT_FILE}"))]
    ok_results = [stored for _, stored in stored_all if stored["preprocessing"].get("status") == "ok"]

    # Case-named copies for unblinded QC; each must be the image its attempt wrote.
    for folder, stored in stored_all:
        if stored["preprocessing"].get("status") == "ok":
            if sha256_file(folder / QC_PNG) != stored["preprocessing"].get("qc_image_sha256"):
                raise ValueError("A QC image differs from the one its attempt recorded.")

            shutil.copyfile(folder / QC_PNG, target / "qc" / f"{stored['case_id']}.png")

    reviewable = sorted(stored["case_id"] for stored in ok_results)
    write_qc_sheet(target / QC_SHEET_NAME, reviewable)
    identical = identical_mask_cases(out_dir, [entry["case_id"] for entry, _, _ in plans])
    summary = summarize(results, diagnosis_groups(gold_dir, [entry["case_id"] for entry, _, _ in plans]), reused)
    summary["cases_in_list"] = len(plans)
    summary["rule_version"] = RULE_VERSION
    summary["variant"] = variant
    summary["setting"] = f"-f {rule['first_pass']['step7_f']} -g {rule['first_pass']['step7_g']}"
    summary["preprocess_only"] = preprocess_only
    summary["newly_preprocessed"] = preprocessed
    summary["scored_from_stored_preprocessing"] = scored
    summary["model_failed"] = sum(
        (result.get("model_run") or {}).get("status") == "failed" for result in results
    )
    summary["qc_sheet_rows"] = len(reviewable)
    summary["identical_mask_cases"] = identical
    name = "run_summary_preprocess.json" if preprocess_only else "run_summary_model.json"
    (target / name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if identical:
        print(f"Warning: {identical} case(s) have identical brain masks in two attempts with "
              "different parameters.", flush=True)

    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--download-list", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True, help="Folder of the IDA download.")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="Results, QC images and qc_review.csv; outside the repository, no spaces.")
    parser.add_argument("--thresholds", type=Path, required=True, help="config/mri_thresholds.json")
    parser.add_argument("--qiu-repo", type=Path, required=True,
                        help=f"Clone of vkola-lab/ncomms2022 at {QIU_COMMIT[:7]}, for the checkpoints.")
    parser.add_argument("--fsl-dir", type=Path, default=os.environ.get("FSLDIR"),
                        help="FSL installation (default: $FSLDIR).")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gold-dir", type=Path, default=None,
                        help="Only for counts by diagnosis group in the summary; never in QC files.")
    parser.add_argument("--strip-variant", choices=VARIANTS, required=True,
                        help="The second skull strip: bet_B or mnimask (mri_model/preprocess.sh).")
    parser.add_argument("--preprocess-only", action="store_true",
                        help="Preprocessing and the QC image only; the model is not run.")
    parser.add_argument("--resume", action="store_true",
                        help=("Reuse attempt folders whose recorded parameters match; "
                              "without it, an existing attempt folder stops the run."))
    return parser


def main(arguments: list[str] | None = None) -> int:
    parser = build_argument_parser()
    parsed = parser.parse_args(arguments)
    out_dir = parsed.out_dir.expanduser().resolve()

    if out_dir == PROJECT_ROOT or PROJECT_ROOT in out_dir.parents:
        parser.error("--out-dir must be outside the repository.")

    if parsed.fsl_dir is None:
        parser.error("FSL not found: set FSLDIR or pass --fsl-dir.")

    check_vendored_files()

    try:
        if parsed.strip_variant == "mnimask":
            check_mask_grid(parsed.fsl_dir)

        backend = QiuBackend(parsed.qiu_repo, parsed.fsl_dir, parsed.device,
                             load_model=not parsed.preprocess_only)
        summary = run_variant(
            parsed.download_list, parsed.image_dir, out_dir, parsed.thresholds, backend,
            variant=parsed.strip_variant, preprocess_only=parsed.preprocess_only,
            resume=parsed.resume,
            gold_dir=parsed.gold_dir,
        )
    except ValueError as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 2

    print("Counts only:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
