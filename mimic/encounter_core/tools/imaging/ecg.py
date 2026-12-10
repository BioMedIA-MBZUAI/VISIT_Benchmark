"""ECG ordering and hybrid waveform readout (NeuroKit2 + ECGFounder).

Machine cart text is eval GT only — never returned by read_ecg.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from encounter_core.tools.context import ToolContext


def _waveform_on_disk(stem: str) -> bool:
    if not stem:
        return False
    return Path(f"{stem}.hea").exists() and Path(f"{stem}.dat").exists()


def _ecg_available(ctx: ToolContext) -> bool:
    """Check if ECG waveform data exists for this case."""
    ecg = ctx.backend.get("ecg_encounter") or {}
    waveform = (ecg.get("waveform_path") or "").strip()
    return _waveform_on_disk(waveform)


def order_ecg(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    available = _ecg_available(ctx)

    # Log attempt when all imaging tools are available
    if ctx.all_imaging_tools:
        ctx.state.log_order_attempt("ecg", available)

    if not available and ctx.all_imaging_tools:
        return {
            "content": (
                "No electrocardiogram is available for this patient. "
                "Consider ordering a different imaging study if clinically indicated."
            ),
            "status": "not_available",
            "modality": "ecg",
        }

    ctx.state.mark_ordered("ecg")
    return {
        "content": (
            "Electrocardiogram ordered. Results will be available via read_ecg "
            "once the tracing is complete."
        ),
        "status": "ordered",
    }


def read_ecg(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    if not ctx.state.ecg_ordered:
        return {
            "content": "Electrocardiogram has not been ordered yet. Call order_ecg() first.",
            "status": "not_ordered",
        }

    ecg = ctx.backend.get("ecg_encounter") or {}
    waveform = (ecg.get("waveform_path") or "").strip()
    exists = _waveform_on_disk(waveform)
    meta = {
        "modality": "ecg",
        "waveform_path": waveform,
        "waveform_exists": exists,
        "video_path": waveform,
    }
    ctx.state.mark_read("ecg")

    if waveform and exists:
        from encounter_core.tools.imaging.ecg_hybrid import interpret_wfdb_stem

        try:
            hybrid = interpret_wfdb_stem(waveform)
        except Exception as exc:  # noqa: BLE001
            return {
                "content": (
                    "ECG tracing was found but hybrid readout failed "
                    f"({exc}). The machine (cart) ECG statement is not returned by this tool."
                ),
                "status": "read",
                "mode": "hybrid_error",
                **meta,
            }
        return {
            "content": hybrid["content"],
            "status": "read",
            "mode": hybrid.get("mode", "hybrid"),
            "metrics": hybrid.get("metrics"),
            "founder_top": (hybrid.get("founder") or {}).get("top"),
            **meta,
        }

    status_line = "found on disk" if exists else "path missing or incomplete on disk"
    return {
        "content": (
            "ECG tracing could not be loaded for hybrid review.\n"
            f"Waveform: {waveform or 'unavailable'} ({status_line})\n\n"
            "The machine (cart) ECG statement is not returned by this tool (by design)."
        ),
        "status": "read",
        "mode": "missing",
        **meta,
    }
