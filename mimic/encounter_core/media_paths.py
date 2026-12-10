"""Where the built MIMIC case pack lives, and rewriting its media paths for this machine.

The case pack (built by the mimic_*_dataset builders) has this layout:
    <ENCOUNTER_DATASET_ROOT>/cases/{echo,cxr,ecg}/*.jsonl
    <ENCOUNTER_DATASET_ROOT>/media/{echo,cxr,ecg}/<case_id>/...
Set ENCOUNTER_DATASET_ROOT; otherwise <repo>/Dataset, then ~/MIMIC_Datasets, is used.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from encounter_core.paths import AGENTS_ROOT

REPO_ROOT = AGENTS_ROOT.parent


def _default_dataset_pack() -> Path:
    """<repo>/Dataset, then ~/MIMIC_Datasets (used when ENCOUNTER_DATASET_ROOT is unset)."""
    legacy = REPO_ROOT / "Dataset"
    if (legacy / "cases").is_dir():
        return legacy
    server_pack = Path.home() / "MIMIC_Datasets"
    if (server_pack / "cases").is_dir():
        return server_pack
    return legacy


DATASET_PACK = Path(os.environ.get("ENCOUNTER_DATASET_ROOT") or _default_dataset_pack()).resolve()

# Bundles written on another machine keep that machine's absolute media paths; anything
# under a portable_mimic_subset/ folder is remapped onto DATASET_PACK.
_LEGACY_PACK_PREFIXES = (str(AGENTS_ROOT / "portable_mimic_subset"),)

_PATH_KEYS = {
    "video_path",
    "report_abspath",
    "waveform_path",
}
_PATH_LIST_KEYS = {
    "dicom_abspaths",
}


def dataset_pack_available() -> bool:
    return (DATASET_PACK / "cases" / "echo" / "initial_subset.jsonl").is_file()


def relocate_media_path(path: str | None, *, case_id: str | None = None, modality: str | None = None) -> str:
    """Map a Linux portable-pack path onto Dataset/media on this machine."""
    raw = (path or "").strip()
    if not raw:
        return raw
    current = Path(raw)
    if current.exists():
        return str(current.resolve())

    remapped: Path | None = None
    for prefix in _LEGACY_PACK_PREFIXES:
        if raw.startswith(prefix):
            remapped = DATASET_PACK / raw[len(prefix) :].lstrip("/")
            break
    if remapped is None and "portable_mimic_subset/" in raw:
        remapped = DATASET_PACK / raw.split("portable_mimic_subset/", 1)[1]

    if remapped is not None:
        if remapped.exists():
            return str(remapped.resolve())
        # waveform stems have no suffix; .hea/.dat sit beside them
        if Path(f"{remapped}.hea").exists() and Path(f"{remapped}.dat").exists():
            return str(remapped)

    if case_id and modality in {"echo", "cxr", "ecg"}:
        media_dir = DATASET_PACK / "media" / modality / case_id
        if media_dir.is_dir():
            if modality == "echo":
                clips = sorted(media_dir.glob("*.mp4"))
                if clips:
                    return str(clips[0].resolve())
            if modality == "cxr":
                dicoms = sorted(media_dir.glob("*.dcm"))
                if dicoms:
                    return str(dicoms[0].resolve())
            if modality == "ecg":
                heads = sorted(media_dir.glob("*.hea"))
                if heads:
                    return str(heads[0].with_suffix(""))

    return str(remapped) if remapped is not None else raw


def relocate_backend(backend: dict[str, Any]) -> dict[str, Any]:
    """Rewrite media paths in a loaded case bundle (mutates and returns backend)."""
    case_id = backend.get("case_id")
    if isinstance(case_id, str):
        case_id = case_id.strip()
    else:
        case_id = None

    def _walk(node: Any, *, modality_hint: str | None = None) -> Any:
        if isinstance(node, dict):
            hint = modality_hint
            if "echo_encounter" in node:
                hint = "echo"
            elif "cxr_encounter" in node:
                hint = "cxr"
            elif "ecg_encounter" in node:
                hint = "ecg"
            out: dict[str, Any] = {}
            for key, value in node.items():
                child_hint = hint
                if key == "echo_encounter":
                    child_hint = "echo"
                elif key == "cxr_encounter":
                    child_hint = "cxr"
                elif key == "ecg_encounter":
                    child_hint = "ecg"
                if key in _PATH_KEYS and isinstance(value, str):
                    out[key] = relocate_media_path(value, case_id=case_id, modality=child_hint)
                elif key in _PATH_LIST_KEYS and isinstance(value, list):
                    out[key] = [
                        relocate_media_path(v, case_id=case_id, modality=child_hint)
                        if isinstance(v, str)
                        else v
                        for v in value
                    ]
                else:
                    out[key] = _walk(value, modality_hint=child_hint)
            return out
        if isinstance(node, list):
            return [_walk(item, modality_hint=modality_hint) for item in node]
        return node

    relocated = _walk(backend)
    backend.clear()
    backend.update(relocated)
    return backend
