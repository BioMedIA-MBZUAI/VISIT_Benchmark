"""Echocardiogram ordering and viewing tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from encounter_core.tools.context import ToolContext


def _echo_available(ctx: ToolContext) -> bool:
    """Check if echocardiogram data exists for this case."""
    echo = ctx.backend.get("echo_encounter") or {}
    video_path = echo.get("video_path", "")
    return bool(video_path and Path(video_path).exists())


def order_echo(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    echo = ctx.backend.get("echo_encounter") or {}
    available = _echo_available(ctx)

    # Log attempt when all imaging tools are available
    if ctx.all_imaging_tools:
        ctx.state.log_order_attempt("echo", available)

    if not available and ctx.all_imaging_tools:
        return {
            "content": (
                "No echocardiogram is available for this patient. "
                "Consider ordering a different imaging study if clinically indicated."
            ),
            "status": "not_available",
            "modality": "echo",
        }

    ctx.state.mark_ordered("echo")
    return {
        "content": (
            "Echocardiogram ordered. Results will be available via read_echo once imaging is complete."
        ),
        "view": echo.get("view"),
        "structure": echo.get("structure"),
        "status": "ordered",
    }


def read_echo(ctx: ToolContext, **_kwargs: Any) -> dict[str, Any]:
    if not ctx.state.echo_ordered:
        return {
            "content": "Echocardiogram has not been ordered yet. Call order_echo() first.",
            "status": "not_ordered",
        }

    echo = ctx.backend.get("echo_encounter") or {}
    video_path = echo.get("video_path", "")
    hint = getattr(ctx, "echo_structure_hint", True)
    meta = {
        "view": echo.get("view"),
        # Without the hint the reader must describe the whole clip; the scored
        # structure is withheld (it still drives scoring via hidden_eval).
        "structure": echo.get("structure") if hint else None,
        "structure_hint": hint,
        "question_type": echo.get("question_type") if hint else None,
        "video_path": video_path,
        "video_exists": bool(video_path and Path(video_path).exists()),
        "modality": "echo",
    }

    ctx.state.mark_read("echo")

    if ctx.vlm_responder:
        try:
            interpretation = ctx.vlm_responder(video_path, meta)
        except Exception as exc:  # noqa: BLE001
            interpretation = (
                f"Vision model failed to read the echocardiogram ({exc}). "
                "Continue from history and chart data."
            )
        return {
            "content": interpretation,
            "status": "read",
            "mode": "vlm",
            **meta,
        }

    return {
        "content": (
            "Echocardiogram clip loaded for review.\n"
            f"View: {meta.get('view', 'unknown')}"
            + (f" | Structure focus: {meta['structure']}" if meta.get("structure") else "")
            + "\n"
            f"Video: {video_path}\n\n"
            "No VLM interpreter is configured. The written echo report is not returned "
            "by this tool (by design)."
        ),
        "status": "read",
        "mode": "stub",
        **meta,
    }
