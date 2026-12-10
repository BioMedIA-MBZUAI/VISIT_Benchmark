"""Subprocess bridge to NV-Reason-CT. An existing report is reused."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from cancer_agentic.config import PROJECT_ROOT
from cancer_agentic.segmentation import SegmentationTimeout, run_command

MODEL_ID = "nvidia/NV-Reason-CT"
ANATOMY_REGION = "abdomen"
REASONING_PROMPT = "Provide a full reasoning analysis of this abdominal CT."


def run_nv_reason(
    *,
    case_id: str,
    ct_path: Path,
    output_root: Path,
    conda_env: str,
    device: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    output_path = output_root / "nv_reason" / case_id / "abdominal_reasoning.json"
    if output_path.is_file():
        return json.loads(output_path.read_text())

    conda = shutil.which("conda")
    if not conda:
        raise RuntimeError("conda is required to launch NV-Reason-CT.")
    if timeout_seconds <= 0:
        raise SegmentationTimeout(
            f"{case_id} abdominal CT reasoning exceeded the case time limit."
        )

    command = [
        conda,
        "run",
        "--no-capture-output",
        "-n",
        conda_env,
        "python",
        str(PROJECT_ROOT / "cancer_agentic" / "nv_reason_worker.py"),
        "--ct",
        str(ct_path),
        "--output",
        str(output_path),
        "--device",
        device,
    ]
    try:
        completed = run_command(
            command,
            cwd=PROJECT_ROOT,
            timeout_seconds=timeout_seconds,
        )
    except SegmentationTimeout as exc:
        output_path.unlink(missing_ok=True)
        raise SegmentationTimeout(
            f"{case_id} abdominal CT reasoning exceeded "
            f"{timeout_seconds:.0f}s and was stopped."
        ) from exc
    if completed.returncode:
        output_path.unlink(missing_ok=True)
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"NV-Reason-CT failed (exit {completed.returncode}): {detail}"
        )
    if not output_path.is_file():
        raise RuntimeError(f"NV-Reason-CT completed without output: {output_path}")
    return json.loads(output_path.read_text())
