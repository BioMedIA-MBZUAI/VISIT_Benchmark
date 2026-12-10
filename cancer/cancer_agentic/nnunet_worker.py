"""Isolated nnU-Net inference worker, intended for the configured conda env."""

from __future__ import annotations

import argparse
from pathlib import Path


def _canonical_model_alias(
    model_dir: Path,
    alias_root: Path,
    canonical_name: str,
) -> Path:
    alias_root.mkdir(parents=True, exist_ok=True)
    alias = alias_root / canonical_name
    if alias.exists() or alias.is_symlink():
        if alias.resolve() != model_dir.resolve():
            raise RuntimeError(f"Model alias points elsewhere: {alias}")
    else:
        alias.symlink_to(model_dir.resolve(), target_is_directory=True)
    return alias


def predict(
    ct_path: Path,
    output_path: Path,
    model_dir: Path,
    canonical_name: str,
    device_name: str,
    checkpoint: str,
) -> None:
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if device_name == "cuda":
        # nnU-Net's own GPU entry point does this. Extra CPU threads can deadlock
        # inside resampling while the model is already resident on the GPU.
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Run on a GPU node or pass "
            "--segmentation-device cpu (CPU inference may be very slow)."
        )

    device = torch.device(device_name)
    alias = _canonical_model_alias(
        model_dir,
        output_path.parent / ".model_aliases",
        canonical_name,
    )
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=device.type == "cuda",
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(alias),
        use_folds=("all",),
        checkpoint_name=checkpoint,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".nii.gz"
    output_stem = str(output_path)
    if output_stem.endswith(suffix):
        output_stem = output_stem[: -len(suffix)]
    # Sequential prediction keeps preprocessing, GPU inference, and mask export
    # in this process. The multiprocess path can deadlock while transferring the
    # preprocessed volume to a second worker.
    predictor.predict_from_files_sequential(
        [[str(ct_path)]],
        [output_stem],
        save_probabilities=False,
        overwrite=True,
    )
    if not output_path.is_file():
        raise RuntimeError(f"nnU-Net did not create the expected mask: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--canonical-name", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--checkpoint", default="checkpoint_best.pth")
    args = parser.parse_args()
    predict(
        args.ct,
        args.output,
        args.model_dir,
        args.canonical_name,
        args.device,
        args.checkpoint,
    )


if __name__ == "__main__":
    main()
