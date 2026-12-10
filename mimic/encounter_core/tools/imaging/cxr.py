"""Chest radiograph ordering and viewing tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from encounter_core.tools.context import ToolContext


def _cxr_available(ctx: ToolContext) -> bool:
    """Check if chest radiograph data exists for this case."""
    cxr = ctx.backend.get("cxr_encounter") or {}
    paths = [p for p in (cxr.get("dicom_abspaths") or []) if p]
    if not paths:
        return False
    first = paths[0]
    return bool(first and Path(first).exists())


def order_cxr(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    cxr = ctx.backend.get("cxr_encounter") or {}
    available = _cxr_available(ctx)

    # Log attempt when all imaging tools are available
    if ctx.all_imaging_tools:
        ctx.state.log_order_attempt("cxr", available)

    if not available and ctx.all_imaging_tools:
        return {
            "content": (
                "No chest radiograph is available for this patient. "
                "Consider ordering a different imaging study if clinically indicated."
            ),
            "status": "not_available",
            "modality": "cxr",
        }

    ctx.state.mark_ordered("cxr")
    views = cxr.get("view_positions") or []
    n = cxr.get("n_dicoms") or len(cxr.get("dicom_ids") or [])
    view_txt = ", ".join(str(v) for v in views if v) or "unspecified"
    return {
        "content": (
            f"Chest radiograph ordered ({n} image(s); views: {view_txt}). "
            "Results will be available via read_cxr once imaging is complete."
        ),
        "n_dicoms": n,
        "view_positions": views,
        "status": "ordered",
    }


def read_cxr(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    if not ctx.state.cxr_ordered:
        return {
            "content": "Chest radiograph has not been ordered yet. Call order_cxr() first.",
            "status": "not_ordered",
        }

    cxr = ctx.backend.get("cxr_encounter") or {}
    paths = [p for p in (cxr.get("dicom_abspaths") or []) if p]
    views = cxr.get("view_positions") or []
    first = paths[0] if paths else ""
    meta = {
        "modality": "cxr",
        "view_positions": views,
        "n_dicoms": len(paths),
        "dicom_paths": paths,
        "video_path": first,
        "image_exists": bool(first and Path(first).exists()),
        # Order-time context (indication, examination). Never include
        # findings/impression — those are eval GT and must stay hidden.
        "indication": cxr.get("indication") or "",
        "examination": cxr.get("examination") or "",
    }
    ctx.state.mark_read("cxr")

    if ctx.vlm_responder and first:
        try:
            interpretation = ctx.vlm_responder(first, meta)
        except Exception as exc:  # noqa: BLE001
            interpretation = (
                f"Vision model failed to read the chest radiograph ({exc}). "
                "Continue from history and chart data."
            )
        return {
            "content": interpretation,
            "status": "read",
            "mode": "vlm",
            **meta,
        }

    view_txt = ", ".join(str(v) for v in views if v) or "unknown"
    return {
        "content": (
            "Chest radiograph images loaded for review.\n"
            f"Views: {view_txt} | Files: {len(paths)}\n"
            f"First image: {first or 'unavailable'}\n\n"
            "No VLM interpreter is configured. The radiology report impression is not "
            "returned by this tool (by design)."
        ),
        "status": "read",
        "mode": "stub",
        **meta,
    }
