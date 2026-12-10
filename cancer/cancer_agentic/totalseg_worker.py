"""Run one TotalSegmentator task and save a multilabel mask."""

from __future__ import annotations

import argparse
from pathlib import Path


def keep_only_labels(mask_path: Path, labels: list[int]) -> None:
    """Zero every label that is not wanted and save the mask again."""
    import nibabel as nib
    import numpy as np

    image = nib.load(str(mask_path))
    data = np.asarray(image.dataobj)
    kept = np.where(np.isin(data, labels), data, 0).astype(np.uint8)
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    temporary = mask_path.with_name(mask_path.name + ".partial.nii.gz")
    nib.save(nib.Nifti1Image(kept, image.affine, header), temporary)
    temporary.replace(mask_path)


MIN_FREE_GPU_GB = 12.0


def check_free_gpu_memory() -> None:
    """Fail fast when other processes leave too little GPU memory.

    TotalSegmentator's worker pool swallows CUDA out-of-memory errors and then
    waits forever, so a clear early error is better than a silent hang.
    """
    import torch

    if not torch.cuda.is_available():
        return
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    free_gb = free_bytes / 1024**3
    if free_gb < MIN_FREE_GPU_GB:
        raise RuntimeError(
            f"Only {free_gb:.1f} GB of {total_bytes / 1024**3:.1f} GB GPU memory "
            f"is free; segmentation needs about {MIN_FREE_GPU_GB:.0f} GB. "
            "Reduce the language model's context size or unload other GPU models."
        )


def predict(
    ct_path: Path,
    output_path: Path,
    task: str,
    device_name: str,
    roi_subset: list[str] | None,
    keep_labels: list[int] | None = None,
) -> None:
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    if task not in class_map:
        installed = ", ".join(sorted(class_map))
        raise RuntimeError(
            f"This TotalSegmentator install has no task '{task}'. "
            f"liver_lesions requires TotalSegmentator 2.18.0 or newer. "
            f"Available tasks: {installed}"
        )

    if device_name == "cuda":
        check_free_gpu_memory()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    totalsegmentator(
        input=str(ct_path),
        output=str(output_path),
        ml=True,
        task=task,
        roi_subset=roi_subset,
        device="gpu" if device_name == "cuda" else device_name,
        quiet=True,
        nr_thr_resamp=1,
        nr_thr_saving=1,
        fast=False,
    )
    if not output_path.is_file():
        raise RuntimeError(f"TotalSegmentator did not write {output_path}")
    if keep_labels:
        keep_only_labels(output_path, keep_labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--roi", action="append", default=[])
    parser.add_argument(
        "--keep-label",
        action="append",
        type=int,
        default=[],
        help="Keep only this label value in the saved mask (repeatable).",
    )
    args = parser.parse_args()
    predict(
        args.ct,
        args.output,
        args.task,
        args.device,
        args.roi or None,
        args.keep_label or None,
    )


if __name__ == "__main__":
    main()
