"""Subprocess bridge to the nnU-Net environment and model checkpoints."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
from pathlib import Path

from cancer_agentic.config import PROJECT_ROOT, SETTINGS


class SegmentationTimeout(RuntimeError):
    """Raised when nnU-Net exceeds the case time limit and its process is killed."""


MODEL_CONFIG = {
    "organs": {
        "model_dir": SETTINGS.organ_model_dir,
        "canonical_name": (
            "nnUNetTrainer__nnUNetPlannerResEncL_torchres_isotropic__3d_fullres"
        ),
    },
    "tumors": {
        "model_dir": SETTINGS.tumor_model_dir,
        "canonical_name": (
            "nnUNetTrainer__nnUNetPlannerResEncM_torchres_isotropic__3d_fullres"
        ),
    },
}


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return


def run_command(
    command: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
) -> subprocess.CompletedProcess[str]:
    """Run a command and kill its whole process group when the timeout expires."""
    process = subprocess.Popen(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _kill_process_group(process.pid)
        stdout, stderr = process.communicate()
        raise SegmentationTimeout(
            f"Command exceeded {timeout_seconds:.0f}s and was stopped."
        ) from exc
    return subprocess.CompletedProcess(command, process.returncode or 0, stdout, stderr)


def run_segmentation(
    *,
    kind: str,
    case_id: str,
    ct_path: Path,
    output_root: Path,
    conda_env: str,
    device: str,
    timeout_seconds: float,
) -> Path:
    if kind not in MODEL_CONFIG:
        raise ValueError(f"Unknown segmentation kind: {kind}")

    config = MODEL_CONFIG[kind]
    model_dir = Path(config["model_dir"])
    checkpoint = model_dir / "fold_all" / "checkpoint_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint is missing: {checkpoint}")

    output_path = output_root / "segmentations" / case_id / f"{kind}.nii.gz"
    if output_path.is_file():
        return output_path

    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to launch the nnU-Net environment.")

    if timeout_seconds <= 0:
        raise SegmentationTimeout(
            f"{case_id} {kind} segmentation exceeded the case time limit."
        )

    # nnU-Net writes its output in place. Predict into a temporary name and rename
    # on success, so an interrupted or failed run never leaves a half-written mask
    # that the cache check above would reuse.
    temporary = output_path.with_name(f"{kind}.partial.nii.gz")
    temporary.unlink(missing_ok=True)
    command = [
        conda,
        "run",
        "--no-capture-output",
        "-n",
        conda_env,
        "python",
        str(PROJECT_ROOT / "cancer_agentic" / "nnunet_worker.py"),
        "--ct",
        str(ct_path),
        "--output",
        str(temporary),
        "--model-dir",
        str(model_dir),
        "--canonical-name",
        str(config["canonical_name"]),
        "--device",
        device,
        "--checkpoint",
        checkpoint.name,
    ]
    try:
        completed = run_command(
            command,
            cwd=PROJECT_ROOT,
            timeout_seconds=timeout_seconds,
        )
    except SegmentationTimeout as exc:
        temporary.unlink(missing_ok=True)
        raise SegmentationTimeout(
            f"{case_id} {kind} segmentation exceeded "
            f"{timeout_seconds:.0f}s and was stopped."
        ) from exc
    if completed.returncode:
        temporary.unlink(missing_ok=True)
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"{kind} segmentation failed (exit {completed.returncode}): {detail}"
        )
    if not temporary.is_file():
        raise RuntimeError(f"Segmentation completed without output: {temporary}")
    temporary.replace(output_path)
    return output_path


def run_totalsegmentator(
    *,
    task: str,
    output_name: str,
    case_id: str,
    ct_path: Path,
    output_root: Path,
    conda_env: str,
    device: str,
    timeout_seconds: float,
    roi_subset: tuple[str, ...] = (),
    keep_labels: tuple[int, ...] = (),
) -> Path:
    """Run one TotalSegmentator task. An existing mask is reused.

    roi_subset only works for the `total` task. Other tasks use keep_labels to
    drop the classes that should not be saved.
    """
    output_path = output_root / "segmentations" / case_id / output_name
    if output_path.is_file():
        return output_path

    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to launch TotalSegmentator.")
    if timeout_seconds <= 0:
        raise SegmentationTimeout(
            f"{case_id} {task} segmentation exceeded the case time limit."
        )

    # Predict into a temporary name and rename on success, as for nnU-Net. A
    # killed parent process (Ctrl-C, OOM) otherwise leaves a half-written or
    # not-yet-filtered mask (liver_vessels before keep_labels) that the cache
    # check above would reuse.
    temporary = output_path.with_name(
        output_name.removesuffix(".nii.gz") + ".partial.nii.gz"
    )
    temporary.unlink(missing_ok=True)
    command = [
        conda,
        "run",
        "--no-capture-output",
        "-n",
        conda_env,
        "python",
        str(PROJECT_ROOT / "cancer_agentic" / "totalseg_worker.py"),
        "--ct",
        str(ct_path),
        "--output",
        str(temporary),
        "--task",
        task,
        "--device",
        device,
    ]
    for roi in roi_subset:
        command.extend(["--roi", roi])
    for label in keep_labels:
        command.extend(["--keep-label", str(label)])
    try:
        completed = run_command(
            command,
            cwd=PROJECT_ROOT,
            timeout_seconds=timeout_seconds,
        )
    except SegmentationTimeout as exc:
        temporary.unlink(missing_ok=True)
        raise SegmentationTimeout(
            f"{case_id} {task} segmentation exceeded "
            f"{timeout_seconds:.0f}s and was stopped."
        ) from exc
    if completed.returncode:
        temporary.unlink(missing_ok=True)
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"{task} segmentation failed (exit {completed.returncode}): {detail}"
        )
    if not temporary.is_file():
        raise RuntimeError(f"TotalSegmentator completed without output: {temporary}")
    temporary.replace(output_path)
    return output_path
