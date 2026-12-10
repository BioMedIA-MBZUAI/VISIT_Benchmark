"""Physician tools, schemas, sequencing constraints, and dispatch."""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any, Callable

import copy
import random

from cancer_agentic.cancers import (
    KIDNEY_LESION_LABELS,
    PANCREAS_LESION_LABELS,
    PANCREAS_PART_LABELS,
    get_profile,
)
from cancer_agentic.config import SETTINGS
from cancer_agentic.context import EncounterContext
from cancer_agentic.imaging import (
    LIVER_SEGMENT_LABELS,
    inspect_ct,
    describe_radiologic_staging,
    locate_overlap,
    save_binary_mask,
    summarize_kidney_organs,
    summarize_lesions,
    summarize_liver_segments,
    summarize_liver_tumors,
    summarize_pancreas_organs,
    summarize_pancreas_parts,
    summarize_selected_organs,
)
from cancer_agentic.nv_reason import run_nv_reason
from cancer_agentic.patient import PatientAgent
from cancer_agentic.segmentation import (
    SegmentationTimeout,
    run_segmentation,
    run_totalsegmentator,
)
from cancer_agentic.staging import describe_kidney_staging, describe_pancreas_staging

SEGMENTATION_TOOLS = (
    "segment_organs",
    "segment_liver_segments",
    "segment_liver_lesions",
    "segment_kidney_lesions",
    "segment_pancreas_parts",
    "segment_pancreas_lesions",
)

# What the short-scan warning calls the organ of interest.
_COVERAGE_ORGAN = {"liver": "liver", "kidney": "kidneys", "pancreas": "pancreas"}
# Cached TotalSegmentator `total` masks. The liver keeps its original name; the
# others use their own so a case never reuses a mask saved with another ROI set.
_ORGAN_MASK_NAME = {
    "liver": "organs_total.nii.gz",
    "kidney": "kidney_organs_total.nii.gz",
    "pancreas": "pancreas_organs_total.nii.gz",
}
# TotalSegmentator `total` classes the liver organ tool saves.
LIVER_TOTAL_ROIS = (
    "kidney_right",
    "kidney_left",
    "liver",
    "stomach",
    "pancreas",
    "portal_vein_and_splenic_vein",
)
_LESION_LABELS = {
    "kidney": KIDNEY_LESION_LABELS,
    "pancreas": PANCREAS_LESION_LABELS,
}
# Output of the AbdomenAtlas organ model (pancreas head, body, tail, celiac trunk).
PANCREAS_PARTS_MASK = "organs.nii.gz"


def ask_patient(ctx: EncounterContext, question: str) -> dict[str, Any]:
    return {"status": "ok", "answer": PatientAgent(ctx.case).answer(question)}


def read_ct_scan(ctx: EncounterContext) -> dict[str, Any]:
    result = inspect_ct(
        ctx.case.ct_path, ctx.case.phase, _COVERAGE_ORGAN[ctx.cancer]
    )
    ctx.state.ct_read = True
    return result


def _require_ct(ctx: EncounterContext) -> dict[str, Any] | None:
    if not ctx.state.ct_read:
        return {"status": "needs_input", "message": "CT reading is needed."}
    return None


def _segment(
    ctx: EncounterContext,
    *,
    task: str,
    output_name: str,
    roi_subset: tuple[str, ...] = (),
    keep_labels: tuple[int, ...] = (),
) -> Path | dict[str, Any]:
    """Run one TotalSegmentator task. The caller marks success after it works."""
    blocked = _require_ct(ctx)
    if blocked:
        return blocked
    return run_totalsegmentator(
        task=task,
        output_name=output_name,
        case_id=ctx.case.case_id,
        ct_path=ctx.case.ct_path,
        output_root=SETTINGS.output_dir,
        conda_env=ctx.conda_env,
        device=ctx.segmentation_device,
        timeout_seconds=ctx.remaining_seconds(),
        roi_subset=roi_subset,
        keep_labels=keep_labels,
    )


def segment_organs(ctx: EncounterContext) -> dict[str, Any]:
    """Save the organs for this cancer: TotalSegmentator `total`, plus liver vessels for liver."""
    if ctx.cancer != "liver":
        return _segment_organs_total_only(ctx)
    try:
        total_mask = _segment(
            ctx,
            task="total",
            output_name="organs_total.nii.gz",
            roi_subset=LIVER_TOTAL_ROIS,
        )
        if isinstance(total_mask, dict):
            return total_mask
        vessels_mask = _segment(
            ctx,
            task="liver_vessels",
            output_name="liver_vessels.nii.gz",
            # roi_subset only works for `total`; keep the vessel class only.
            keep_labels=(1,),
        )
        if isinstance(vessels_mask, dict):
            return vessels_mask
        result = summarize_selected_organs(total_mask, vessels_mask)
        ctx.state.organs_segmented = True
        return result
    except SegmentationTimeout:
        raise
    except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent
        return {"status": "error", "error": str(exc)}


def _segment_organs_total_only(ctx: EncounterContext) -> dict[str, Any]:
    """Kidney: both kidneys, adrenals, vena cava. Pancreas: pancreas, duodenum, stomach."""
    profile = ctx.profile
    try:
        total_mask = _segment(
            ctx,
            task="total",
            output_name=_ORGAN_MASK_NAME[ctx.cancer],
            roi_subset=profile.organ_names,
        )
        if isinstance(total_mask, dict):
            return total_mask
        if ctx.cancer == "kidney":
            result = summarize_kidney_organs(total_mask, profile.organ_labels)
        else:
            result = summarize_pancreas_organs(total_mask, profile.organ_labels)
        ctx.state.organs_segmented = True
        return result
    except SegmentationTimeout:
        raise
    except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent
        return {"status": "error", "error": str(exc)}


def segment_liver_segments(ctx: EncounterContext) -> dict[str, Any]:
    try:
        mask = _segment(
            ctx,
            task="liver_segments",
            output_name="liver_segments.nii.gz",
        )
        if isinstance(mask, dict):
            return mask
        result = summarize_liver_segments(mask)
        ctx.state.liver_segments_segmented = True
        return result
    except SegmentationTimeout:
        raise
    except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent
        return {"status": "error", "error": str(exc)}


def segment_liver_lesions(ctx: EncounterContext) -> dict[str, Any]:
    blocked = _require_ct(ctx)
    if blocked:
        return blocked
    try:
        if ctx.use_reference_masks:
            mask = (
                ctx.case.ct_path.parent
                / "segmentations"
                / "liver_lesion.nii.gz"
            )
            if not mask.is_file():
                raise FileNotFoundError(f"Reference liver mask not found: {mask}")
            result = summarize_liver_tumors(mask)
            result["source"] = "reference_mask_pipeline_test_only"
            ctx.state.liver_lesions_segmented = True
            return result
        produced = _segment(
            ctx,
            task="liver_lesions",
            output_name="liver_lesions.nii.gz",
        )
        if isinstance(produced, dict):
            return produced
        result = summarize_liver_tumors(produced)
        result["source"] = "liver_lesions"
        ctx.state.liver_lesions_segmented = True
        return result
    except SegmentationTimeout:
        raise
    except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent
        return {"status": "error", "error": str(exc)}


def _segment_nnunet_lesions(ctx: EncounterContext) -> dict[str, Any]:
    """Kidney or pancreas tumors from the AbdomenAtlas lesion model (Dataset225).

    The model writes one multi-organ label map (tumors.nii.gz); the tumor voxels
    of this cancer are saved as a binary mask the other tools measure.
    """
    blocked = _require_ct(ctx)
    if blocked:
        return blocked
    profile = ctx.profile
    try:
        if ctx.use_reference_masks:
            mask = _lesion_mask_path(ctx)
            if not mask.is_file():
                raise FileNotFoundError(f"Reference {ctx.cancer} mask not found: {mask}")
            result = summarize_lesions(mask)
            result["source"] = "reference_mask_pipeline_test_only"
            ctx.state.lesions_segmented = True
            return result
        prediction = run_segmentation(
            kind="tumors",
            case_id=ctx.case.case_id,
            ct_path=ctx.case.ct_path,
            output_root=SETTINGS.output_dir,
            conda_env=ctx.conda_env,
            device=ctx.segmentation_device,
            timeout_seconds=ctx.remaining_seconds(),
        )
        mask = save_binary_mask(
            prediction, _LESION_LABELS[ctx.cancer], _mask_path(ctx, profile.lesion_mask)
        )
        result = summarize_lesions(mask)
        result["source"] = "abdomenatlas_lesion_model"
        ctx.state.lesions_segmented = True
        return result
    except SegmentationTimeout:
        raise
    except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent
        return {"status": "error", "error": str(exc)}


def segment_kidney_lesions(ctx: EncounterContext) -> dict[str, Any]:
    return _segment_nnunet_lesions(ctx)


def segment_pancreas_lesions(ctx: EncounterContext) -> dict[str, Any]:
    return _segment_nnunet_lesions(ctx)


def segment_pancreas_parts(ctx: EncounterContext) -> dict[str, Any]:
    """Pancreatic head, body, and tail (and the celiac trunk) from the organ model."""
    blocked = _require_ct(ctx)
    if blocked:
        return blocked
    try:
        mask = run_segmentation(
            kind="organs",
            case_id=ctx.case.case_id,
            ct_path=ctx.case.ct_path,
            output_root=SETTINGS.output_dir,
            conda_env=ctx.conda_env,
            device=ctx.segmentation_device,
            timeout_seconds=ctx.remaining_seconds(),
        )
        result = summarize_pancreas_parts(mask)
        ctx.state.pancreas_parts_segmented = True
        return result
    except SegmentationTimeout:
        raise
    except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent
        return {"status": "error", "error": str(exc)}


def _mask_path(ctx: EncounterContext, name: str) -> Path:
    return SETTINGS.output_dir / "segmentations" / ctx.case.case_id / name


def _lesion_mask_path(ctx: EncounterContext) -> Path:
    profile = ctx.profile
    if ctx.use_reference_masks:
        return ctx.case.ct_path.parent / "segmentations" / profile.reference_mask
    return _mask_path(ctx, profile.lesion_mask)


def compute_volumes(ctx: EncounterContext) -> dict[str, Any]:
    """Measure organ and tumor volumes from the saved masks (liver: Couinaud segments)."""
    if ctx.cancer == "kidney":
        return _compute_volumes_kidney(ctx)
    if ctx.cancer == "pancreas":
        return _compute_volumes_pancreas(ctx)
    needed = _needs_segmentation(
        "" if ctx.state.liver_segments_segmented else "Liver segment segmentation is needed.",
        "" if ctx.state.liver_lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    segments_path = _mask_path(ctx, "liver_segments.nii.gz")
    lesions_path = _lesion_mask_path(ctx)
    if not segments_path.is_file() or not lesions_path.is_file():
        return {
            "status": "error",
            "error": "Segmentation masks are missing, so volumes cannot be computed.",
        }
    try:
        segments = summarize_liver_segments(segments_path)
        lesions = summarize_liver_tumors(lesions_path)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.volumes_computed = True
    liver_ml = segments["liver_volume_ml"]
    result = {
        "status": "ok",
        "liver_volume_ml": liver_ml,
        "couinaud_segment_volumes_ml": segments["structure_volumes_ml"],
        "liver_scan_coverage": segments["scan_coverage"],
        "lesion_count": lesions["lesion_count"],
        "total_lesion_volume_ml": lesions["total_lesion_volume_ml"],
        "lesions": lesions["lesions"],
        "lesions_not_listed": lesions["lesions_not_listed"],
        "volume_not_listed_ml": lesions["volume_not_listed_ml"],
        "ignored_small_fragments": lesions["ignored_small_fragments"],
        "counting_rule": lesions["counting_rule"],
    }
    if liver_ml > 0:
        result["lesion_fraction_of_liver_percent"] = round(
            lesions["total_lesion_volume_ml"] / liver_ml * 100, 2
        )
    return result


def _tumor_fields(lesions: dict[str, Any]) -> dict[str, Any]:
    return {
        "lesion_count": lesions["lesion_count"],
        "total_lesion_volume_ml": lesions["total_lesion_volume_ml"],
        "lesions": lesions["lesions"],
        "lesions_not_listed": lesions["lesions_not_listed"],
        "volume_not_listed_ml": lesions["volume_not_listed_ml"],
        "ignored_small_fragments": lesions["ignored_small_fragments"],
        "counting_rule": lesions["counting_rule"],
    }


def _compute_volumes_kidney(ctx: EncounterContext) -> dict[str, Any]:
    needed = _needs_segmentation(
        "" if ctx.state.organs_segmented else "Organ segmentation is needed.",
        "" if ctx.state.lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    organs_path = _mask_path(ctx, _ORGAN_MASK_NAME["kidney"])
    lesions_path = _lesion_mask_path(ctx)
    if not organs_path.is_file() or not lesions_path.is_file():
        return {
            "status": "error",
            "error": "Segmentation masks are missing, so volumes cannot be computed.",
        }
    try:
        kidneys = summarize_kidney_organs(organs_path, ctx.profile.organ_labels)
        lesions = summarize_lesions(lesions_path)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.volumes_computed = True
    return {
        "status": "ok",
        "kidney_right_volume_ml": kidneys["kidney_right_volume_ml"],
        "kidney_left_volume_ml": kidneys["kidney_left_volume_ml"],
        "kidney_volume_ml": kidneys["kidney_volume_ml"],
        "kidney_scan_coverage": kidneys["scan_coverage"],
        **_tumor_fields(lesions),
    }


def _compute_volumes_pancreas(ctx: EncounterContext) -> dict[str, Any]:
    needed = _needs_segmentation(
        "" if ctx.state.pancreas_parts_segmented else "Pancreas part segmentation is needed.",
        "" if ctx.state.lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    parts_path = _mask_path(ctx, PANCREAS_PARTS_MASK)
    lesions_path = _lesion_mask_path(ctx)
    if not parts_path.is_file() or not lesions_path.is_file():
        return {
            "status": "error",
            "error": "Segmentation masks are missing, so volumes cannot be computed.",
        }
    try:
        parts = summarize_pancreas_parts(parts_path)
        lesions = summarize_lesions(lesions_path)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.volumes_computed = True
    result = {
        "status": "ok",
        "pancreas_volume_ml": parts["pancreas_volume_ml"],
        "pancreas_part_volumes_ml": parts["structure_volumes_ml"],
        "pancreas_parts_not_found": parts["parts_not_found"],
        "celiac_trunk_volume_ml": parts["celiac_trunk_volume_ml"],
        "pancreas_scan_coverage": parts["scan_coverage"],
        **_tumor_fields(lesions),
    }
    organs_path = _mask_path(ctx, _ORGAN_MASK_NAME["pancreas"])
    if ctx.state.organs_segmented and organs_path.is_file():
        total = summarize_pancreas_organs(organs_path, ctx.profile.organ_labels)
        result["pancreas_volume_whole_organ_mask_ml"] = total["pancreas_volume_ml"]
    return result


def _needs_segmentation(*messages: str) -> dict[str, Any] | None:
    needed = [message for message in messages if message]
    if not needed:
        return None
    return {"status": "needs_input", "message": " ".join(needed)}


def locate_tumor_organ(ctx: EncounterContext) -> dict[str, Any]:
    """Find which saved organ mask contains the tumor."""
    needed = _needs_segmentation(
        "" if ctx.state.organs_segmented else "Organ segmentation is needed.",
        "" if ctx.state.liver_lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    organs_path = _mask_path(ctx, _ORGAN_MASK_NAME[ctx.cancer])
    lesions_path = _lesion_mask_path(ctx)
    if not organs_path.is_file() or not lesions_path.is_file():
        return {"status": "error", "error": "Organ or lesion mask is missing."}
    labels = ctx.profile.organ_labels
    try:
        # Kidney and pancreas tumors often replace tissue the organ mask labels,
        # so their outside voxels are also credited to the nearest structure.
        result = locate_overlap(
            lesions_path,
            organs_path,
            labels,
            assign_outside_to_nearest=ctx.cancer != "liver",
        )
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.tumor_organ_located = True
    result["checked_structures"] = list(labels.values())
    return result


def locate_liver_lesion_segment(ctx: EncounterContext) -> dict[str, Any]:
    """Find which Couinaud segments contain the liver lesion."""
    needed = _needs_segmentation(
        "" if ctx.state.liver_segments_segmented else "Liver segment segmentation is needed.",
        "" if ctx.state.liver_lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    segments_path = _mask_path(ctx, "liver_segments.nii.gz")
    lesions_path = _lesion_mask_path(ctx)
    if not segments_path.is_file() or not lesions_path.is_file():
        return {"status": "error", "error": "Liver-segment or lesion mask is missing."}
    try:
        result = locate_overlap(lesions_path, segments_path, LIVER_SEGMENT_LABELS)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.liver_lesion_segment_located = True
    return result


def locate_pancreas_lesion_part(ctx: EncounterContext) -> dict[str, Any]:
    """Find which pancreatic parts (head, body, tail) contain the tumor."""
    needed = _needs_segmentation(
        "" if ctx.state.pancreas_parts_segmented else "Pancreas part segmentation is needed.",
        "" if ctx.state.lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    parts_path = _mask_path(ctx, PANCREAS_PARTS_MASK)
    lesions_path = _lesion_mask_path(ctx)
    if not parts_path.is_file() or not lesions_path.is_file():
        return {"status": "error", "error": "Pancreas-part or lesion mask is missing."}
    try:
        result = locate_overlap(
            lesions_path,
            parts_path,
            PANCREAS_PART_LABELS,
            assign_outside_to_nearest=True,
        )
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.pancreas_lesion_part_located = True
    return result


def _staging_kidney(ctx: EncounterContext) -> dict[str, Any]:
    needed = _needs_segmentation(
        "" if ctx.state.organs_segmented else "Organ segmentation is needed.",
        "" if ctx.state.lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    organs_path = _mask_path(ctx, _ORGAN_MASK_NAME["kidney"])
    lesions_path = _lesion_mask_path(ctx)
    if not organs_path.is_file() or not lesions_path.is_file():
        return {"status": "error", "error": "Organ or tumor mask is missing."}
    try:
        result = describe_kidney_staging(lesions_path, organs_path)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.staging_information_provided = True
    return result


def _staging_pancreas(ctx: EncounterContext) -> dict[str, Any]:
    needed = _needs_segmentation(
        "" if ctx.state.organs_segmented else "Organ segmentation is needed.",
        "" if ctx.state.pancreas_parts_segmented else "Pancreas part segmentation is needed.",
        "" if ctx.state.lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    organs_path = _mask_path(ctx, _ORGAN_MASK_NAME["pancreas"])
    parts_path = _mask_path(ctx, PANCREAS_PARTS_MASK)
    lesions_path = _lesion_mask_path(ctx)
    if not all(path.is_file() for path in (organs_path, parts_path, lesions_path)):
        return {"status": "error", "error": "Organ, pancreas-part, or tumor mask is missing."}
    try:
        result = describe_pancreas_staging(lesions_path, organs_path, parts_path)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.staging_information_provided = True
    return result


def provide_staging_information(ctx: EncounterContext) -> dict[str, Any]:
    """State what the masks show for staging. Liver: burden and stomach or vessel overlap.

    Kidney and pancreas: size category and local-extent facts from the T rules.
    None of them is a stage.
    """
    if ctx.cancer == "kidney":
        return _staging_kidney(ctx)
    if ctx.cancer == "pancreas":
        return _staging_pancreas(ctx)
    needed = _needs_segmentation(
        "" if ctx.state.organs_segmented else "Organ segmentation is needed.",
        "" if ctx.state.liver_lesions_segmented else "Lesion segmentation is needed.",
    )
    if needed:
        return needed
    organs_path = _mask_path(ctx, "organs_total.nii.gz")
    vessels_path = _mask_path(ctx, "liver_vessels.nii.gz")
    lesions_path = _lesion_mask_path(ctx)
    if not organs_path.is_file() or not vessels_path.is_file() or not lesions_path.is_file():
        return {
            "status": "error",
            "error": "Organ, vessel, or lesion mask is missing.",
        }
    try:
        result = describe_radiologic_staging(lesions_path, organs_path, vessels_path)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    ctx.state.staging_information_provided = True
    return result


def reason_abdominal_ct(ctx: EncounterContext) -> dict[str, Any]:
    """Return an NV-Reason-CT reasoning report for the abdominal crop."""
    if not ctx.state.ct_read:
        return {"status": "needs_input", "message": "CT reading is needed."}
    try:
        result = run_nv_reason(
            case_id=ctx.case.case_id,
            ct_path=ctx.case.ct_path,
            output_root=SETTINGS.output_dir,
            conda_env=ctx.conda_env,
            device=ctx.segmentation_device,
            timeout_seconds=ctx.remaining_seconds(),
        )
    except SegmentationTimeout:
        raise
    except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent
        return {"status": "error", "error": str(exc)}
    ctx.state.ct_reasoning_completed = True
    return result


def submit_report(ctx: EncounterContext, report: str) -> dict[str, Any]:
    if not report.strip():
        return {"status": "error", "error": "The report cannot be empty."}
    ctx.state.report = report.strip()
    ctx.state.submitted = True
    return {"status": "submitted", "report": ctx.state.report}


TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "ask_patient": ask_patient,
    "read_ct_scan": read_ct_scan,
    "segment_organs": segment_organs,
    "segment_liver_segments": segment_liver_segments,
    "segment_liver_lesions": segment_liver_lesions,
    "compute_volumes": compute_volumes,
    "locate_tumor_organ": locate_tumor_organ,
    "locate_liver_lesion_segment": locate_liver_lesion_segment,
    "segment_kidney_lesions": segment_kidney_lesions,
    "segment_pancreas_parts": segment_pancreas_parts,
    "segment_pancreas_lesions": segment_pancreas_lesions,
    "locate_pancreas_lesion_part": locate_pancreas_lesion_part,
    "provide_staging_information": provide_staging_information,
    "reason_abdominal_ct": reason_abdominal_ct,
    "submit_report": submit_report,
}


def _no_argument_schema(name: str, description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }


# Every tool schema. The liver tools come first, in their original order.
ALL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "ask_patient",
            "description": "Ask the patient for age and/or sex only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A question asking for age, sex, or both.",
                    }
                },
                "required": ["question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_ct_scan",
            "description": "Load the CancerVerse CT and return acquisition metadata and basic intensity checks.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "segment_organs",
            "description": "Segment the liver, kidneys, pancreas, stomach, portal vein, and liver vessels.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "segment_liver_segments",
            "description": "Segment the liver into Couinaud segments and return each segment volume.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "locate_tumor_organ",
            "description": "Check which segmented organ contains the tumor. Uses the saved organ and lesion masks.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "locate_liver_lesion_segment",
            "description": "Check which Couinaud liver segments contain the liver lesion.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reason_abdominal_ct",
            "description": (
                "Return an NV-Reason-CT reasoning report for this CT. "
                "The anatomy region is abdomen."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "provide_staging_information",
            "description": (
                "State the lesion count, total lesion volume, and how much the "
                "lesion overlaps, or how close it is to, the stomach and "
                "vessels. This is radiologic text only and is not a formal "
                "cancer stage."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_volumes",
            "description": "Compute Couinaud liver-segment volumes and liver-lesion volumes from the saved segmentations.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "segment_liver_lesions",
            "description": "Segment liver lesions.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_report",
            "description": (
                "Submit the final report. This should be your last action. "
                "Aggregate the information returned by the tools into the report."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "report": {
                        "type": "string",
                        "description": "Final radiology-style report with findings, impression, and limitations.",
                    }
                },
                "required": ["report"],
                "additionalProperties": False,
            },
        },
    },
]


ALL_TOOL_SCHEMAS.extend(
    [
        _no_argument_schema(
            "segment_kidney_lesions",
            "Segment kidney tumors (AbdomenAtlas lesion model).",
        ),
        _no_argument_schema(
            "segment_pancreas_parts",
            "Segment the pancreatic head, body, and tail (and the celiac trunk) "
            "and return each part's volume.",
        ),
        _no_argument_schema(
            "segment_pancreas_lesions",
            "Segment pancreatic tumors (AbdomenAtlas lesion model).",
        ),
        _no_argument_schema(
            "locate_pancreas_lesion_part",
            "Check which pancreatic parts (head, body, tail) contain the tumor.",
        ),
    ]
)

# Tool descriptions that differ from the liver wording, by cancer.
_DESCRIPTION_OVERRIDES: dict[str, dict[str, str]] = {
    "kidney": {
        "segment_organs": (
            "Segment the right and left kidneys, the adrenal glands, and the "
            "inferior vena cava."
        ),
        "compute_volumes": (
            "Compute right and left kidney volumes and the kidney tumor count, "
            "volumes, and greatest dimensions from the saved segmentations."
        ),
        "locate_tumor_organ": (
            "Check which segmented structure (kidney, adrenal gland, inferior "
            "vena cava) contains the tumor. Uses the saved organ and tumor masks."
        ),
        "provide_staging_information": (
            "State the tumor count, volume, greatest dimension and size-based T "
            "category (T1a, T1b, T2a, T2b), how much of the tumor lies in the "
            "kidney, and how much it overlaps, or how close it is to, the "
            "inferior vena cava and the adrenal gland on the same side. Lists "
            "the T criteria a segmentation cannot show. This is radiologic text "
            "only and is not a formal cancer stage."
        ),
    },
    "pancreas": {
        "segment_organs": "Segment the pancreas, duodenum, and stomach.",
        "compute_volumes": (
            "Compute pancreatic head, body, and tail volumes and the pancreatic "
            "tumor count, volumes, and greatest dimensions from the saved "
            "segmentations."
        ),
        "locate_tumor_organ": (
            "Check which segmented organ (pancreas, duodenum, stomach) contains "
            "the tumor. Uses the saved organ and tumor masks."
        ),
        "provide_staging_information": (
            "State the tumor count, volume, greatest dimension and size-based "
            "category (T1 up to 2 cm, T2 over 2 cm), how much of the tumor lies "
            "in the pancreas, and how much it overlaps, or how close it is to, "
            "the celiac trunk. Lists the T criteria a segmentation cannot show, "
            "including superior mesenteric artery involvement. This is "
            "radiologic text only and is not a formal cancer stage."
        ),
    },
}


def tool_schemas(cancer: str = "liver") -> list[dict[str, Any]]:
    """The tools offered for one cancer, with that cancer's descriptions."""
    profile = get_profile(cancer)
    overrides = _DESCRIPTION_OVERRIDES.get(cancer, {})
    by_name = {schema["function"]["name"]: schema for schema in ALL_TOOL_SCHEMAS}
    if cancer == "liver":
        names = [n for n in by_name if n in profile.tool_names]
    else:
        names = list(profile.tool_names)
    schemas = []
    for name in names:
        schema = copy.deepcopy(by_name[name])
        if name in overrides:
            schema["function"]["description"] = overrides[name]
        schemas.append(schema)
    return schemas


# The liver tool list (the original default).
TOOL_SCHEMAS: list[dict[str, Any]] = tool_schemas("liver")


ONCE_ONLY_TOOLS = {
    "ask_patient",
    "read_ct_scan",
    "compute_volumes",
    "locate_tumor_organ",
    "locate_liver_lesion_segment",
    "locate_pancreas_lesion_part",
    "provide_staging_information",
    "reason_abdominal_ct",
    *SEGMENTATION_TOOLS,
}
# A tool that ends in an error can be tried again, up to this many failures.
MAX_FAILED_ATTEMPTS = 2


def available_tool_schemas(ctx: EncounterContext) -> list[dict[str, Any]]:
    """Offer each tool until it succeeds or fails too often.

    A call that was blocked, needed input, or errored does not use up the tool.
    """
    finished: set[str] = set()
    failures: dict[str, int] = {}
    for entry in ctx.state.tool_log:
        name = entry["tool"]
        if name not in ONCE_ONLY_TOOLS:
            continue
        status = entry["result"].get("status")
        if status == "ok":
            finished.add(name)
        elif status in {"error", "timeout"}:
            failures[name] = failures.get(name, 0) + 1
    finished.update(
        name for name, count in failures.items() if count >= MAX_FAILED_ATTEMPTS
    )
    schemas = tool_schemas(ctx.cancer)
    # Shuffled so the list order suggests no workflow: the same order on every
    # turn of a case, different between cases, and reproducible (string seeds
    # are hashed with SHA-512, not hash()).
    random.Random(f"tool-order:{ctx.cancer}:{ctx.case.case_id}").shuffle(schemas)
    return [schema for schema in schemas if schema["function"]["name"] not in finished]


def _argument_problem(
    function: Any, ctx: EncounterContext, arguments: dict[str, Any]
) -> str | None:
    """Why `arguments` do not fit the tool's signature (None when they do)."""
    signature = inspect.signature(function)
    try:
        signature.bind(ctx, **arguments)
    except TypeError as exc:
        accepted = list(signature.parameters)[1:]
        return (
            f"Invalid arguments for this tool ({exc}). "
            f"It accepts: {accepted if accepted else 'no arguments'}."
        )
    return None


def execute_tool(
    ctx: EncounterContext,
    name: str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    arguments = arguments or {}
    if ctx.state.submitted:
        return {
            "status": "blocked",
            "error": "The report has been submitted; the encounter is closed.",
        }
    # A tool from another cancer's set is unknown here, so a kidney encounter
    # cannot call a liver-only tool.
    function = TOOL_FUNCTIONS.get(name) if name in ctx.profile.tool_names else None
    started = time.monotonic()
    if function is None:
        result = {"status": "error", "error": f"Unknown tool: {name}"}
    elif (problem := _argument_problem(function, ctx, arguments)) is not None:
        # The model sent arguments the tool does not take; tell it instead of
        # failing the whole case.
        result = {"status": "error", "error": problem}
    else:
        try:
            result = function(ctx, **arguments)
        except SegmentationTimeout as exc:
            # Keep the timed-out call in the log before ending the case.
            ctx.log_tool(
                name,
                arguments,
                {"status": "timeout", "error": str(exc)},
                duration_seconds=time.monotonic() - started,
            )
            raise
    ctx.log_tool(
        name, arguments, result, duration_seconds=time.monotonic() - started
    )
    return result
