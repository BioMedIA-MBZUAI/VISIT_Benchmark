"""Kidney and pancreas staging facts that a segmentation can supply.

Neither tool assigns a final T category. Each states only the parts of the
attached T-staging rules that can be measured from the masks, and lists the
parts that cannot be (so the physician does not invent them).

Kidney (size and local extent):
  T1a <= 4 cm, T1b > 4 to 7 cm, T2a > 7 to 10 cm, T2b > 10 cm, all limited to the
  kidney; T3a renal vein or perinephric / renal sinus fat; T3b vena cava below the
  diaphragm; T3c vena cava above the diaphragm or its wall; T4 beyond Gerota's
  fascia, including the ipsilateral adrenal gland.
  Measurable here: greatest dimension, how much of the tumor lies in the kidney,
  and overlap or distance to the inferior vena cava and the ipsilateral adrenal.

Pancreas (size and local extent):
  T1 <= 2 cm, T2 > 2 cm, both limited to the pancreas; T3 beyond the pancreas
  without celiac axis or superior mesenteric artery (SMA) involvement; T4 celiac
  axis or SMA involved.
  Measurable here: greatest dimension, how much of the tumor lies in the
  pancreas, and overlap or distance to the celiac trunk. There is no SMA mask.

Greatest dimension is the largest 3D extent of the segmented tumor, not the
axial measurement a radiologist would draw.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from cancer_agentic.cancers import (
    CELIAC_TRUNK_LABELS,
    PANCREAS_PART_LABELS,
    TOTALSEG_IDS,
)
from cancer_agentic.imaging import (
    LESION_CONNECTIVITY,
    MAX_LISTED_LESIONS,
    MIN_LESION_VOLUME_ML,
    STAGING_DISTANCE_LIMIT_MM,
    _relation_sentence,
    _select_lesion_binary,
    _structure_relation,
    max_diameter_mm,
)

KIDNEY_SIZE_BANDS_MM = (
    (40.0, "T1a", "4 cm or less"),
    (70.0, "T1b", "more than 4 cm to 7 cm"),
    (100.0, "T2a", "more than 7 cm to 10 cm"),
    (float("inf"), "T2b", "more than 10 cm"),
)
PANCREAS_SIZE_BANDS_MM = (
    (20.0, "T1", "2 cm or less"),
    (float("inf"), "T2", "more than 2 cm"),
)

DISCLAIMER = (
    "This is radiologic information only and is not a cancer stage. Accurate "
    "staging needs pathology and clinical assessment, which this CT does not "
    "provide."
)
OVERLAP_CAUTION = (
    "Overlap or closeness on a segmentation does not by itself show invasion."
)

KIDNEY_NOT_ASSESSABLE = (
    "renal vein or segmental branch involvement (T3a)",
    "perirenal or renal sinus fat invasion (T3a)",
    "Gerota's fascia (T4)",
    "whether vena cava involvement is below or above the diaphragm (T3b vs T3c)",
    "lymph nodes and distant metastases",
)
PANCREAS_NOT_ASSESSABLE = (
    "superior mesenteric artery involvement (no SMA segmentation is available)",
    "extension beyond the pancreas, which a segmentation boundary cannot confirm",
    "lymph nodes and distant metastases",
)


def size_category(
    greatest_dimension_mm: float, bands: tuple[tuple[float, str, str], ...]
) -> tuple[str, str]:
    """(category, size wording) for a greatest dimension in mm."""
    for upper, category, wording in bands:
        if greatest_dimension_mm <= upper:
            return category, wording
    raise ValueError("size bands must end with an infinite upper bound")


def _load_grid(path: Path, reference: nib.Nifti1Image, lesion_name: str) -> np.ndarray:
    image = nib.load(str(path))
    if image.shape != reference.shape or not np.allclose(
        reference.affine, image.affine, atol=1e-3
    ):
        raise ValueError(f"{lesion_name} and {path.name} are not on the same grid")
    return np.asarray(image.dataobj)


def _window(
    box: tuple[slice, ...],
    spacing: tuple[float, float, float],
    shape: tuple[int, ...],
) -> tuple[slice, ...]:
    """The tumor's bounding box widened by the distance search limit."""
    return tuple(
        slice(
            max(0, axis_slice.start - int(math.ceil(STAGING_DISTANCE_LIMIT_MM / step))),
            min(size, axis_slice.stop + int(math.ceil(STAGING_DISTANCE_LIMIT_MM / step))),
        )
        for axis_slice, step, size in zip(box, spacing, shape)
    )


def _counted_tumors(lesion_path: Path):
    """Counted tumors, largest first, plus the label grid and geometry.

    Same rule as the volume tool: 26-connected components of at least
    MIN_LESION_VOLUME_ML. Only the largest MAX_LISTED_LESIONS get a window and
    a hull diameter; the rest are only counted.
    """
    image = nib.load(str(lesion_path))
    binary, _ = _select_lesion_binary(np.asarray(image.dataobj))
    spacing = tuple(float(v) for v in image.header.get_zooms()[:3])
    voxel_ml = float(np.prod(spacing)) / 1000.0
    labeled, count = ndimage.label(binary, structure=LESION_CONNECTIVITY)
    tumors: list[dict[str, Any]] = []
    ignored = 0
    if count:
        sizes = np.bincount(labeled.ravel(), minlength=count + 1)
        boxes = ndimage.find_objects(labeled)
        for index in range(count):
            volume_ml = float(sizes[index + 1]) * voxel_ml
            if volume_ml < MIN_LESION_VOLUME_ML:
                ignored += 1
                continue
            tumors.append(
                {"volume_ml": volume_ml, "box": boxes[index], "label": index + 1}
            )
    tumors.sort(key=lambda item: item["volume_ml"], reverse=True)
    for rank, tumor in enumerate(tumors, start=1):
        tumor["tumor"] = rank
        if rank > MAX_LISTED_LESIONS:
            continue
        tumor["greatest_dimension_mm"] = max_diameter_mm(
            labeled[tumor["box"]] == tumor["label"], spacing
        )
        tumor["window"] = _window(tumor["box"], spacing, binary.shape)
        tumor["mask"] = labeled[tumor["window"]] == tumor["label"]
    return tumors, spacing, voxel_ml, image, ignored


def _relation(
    mask: np.ndarray,
    structure: np.ndarray,
    found_in_scan: bool,
    spacing: tuple[float, float, float],
    voxel_ml: float,
) -> dict[str, Any]:
    """Overlap, or distance up to the search limit, to a structure.

    The masks are windows around the tumor, so a structure that is only far away
    looks empty there. `found_in_scan` says whether the segmentation found it
    anywhere, which keeps "not found" apart from "more than 30 mm away".
    """
    relation = _structure_relation(mask, structure, spacing, voxel_ml)
    relation["structure_found"] = bool(found_in_scan)
    return relation


def _present_labels(volume: np.ndarray) -> set[int]:
    return {int(value) for value in np.unique(volume)}


def _relation_summary(relation: dict[str, Any]) -> dict[str, Any]:
    return {
        "structure_found": relation["structure_found"],
        "overlaps": relation["overlaps"],
        "overlap_volume_ml": relation["overlap_volume_ml"],
        "fraction_of_tumor": relation["fraction_of_lesion"],
        "min_distance_mm": relation["min_distance_mm"],
    }


def _containment(
    tumor_mask: np.ndarray, organ: np.ndarray, voxel_ml: float
) -> dict[str, Any]:
    voxels = int(tumor_mask.sum())
    inside = int((tumor_mask & organ).sum())
    return {
        "inside_volume_ml": round(inside * voxel_ml, 3),
        "outside_volume_ml": round((voxels - inside) * voxel_ml, 3),
        "fraction_inside": round(inside / voxels, 4) if voxels else 0.0,
    }


def _header(cancer: str, tumors: list[dict[str, Any]], ignored: int) -> dict[str, Any]:
    return {
        "status": "ok",
        "cancer": cancer,
        "lesion_count": len(tumors),
        "total_lesion_volume_ml": round(sum(t["volume_ml"] for t in tumors), 3),
        "ignored_small_fragments": ignored,
    }


def _opening_sentences(result: dict[str, Any]) -> list[str]:
    return [
        DISCLAIMER,
        f"Tumor count is {result['lesion_count']}. "
        f"Total tumor volume is {result['total_lesion_volume_ml']} mL.",
    ]


def _no_tumor(result: dict[str, Any], sentences: list[str]) -> dict[str, Any]:
    result["tumors"] = []
    result["information"] = " ".join(
        sentences + ["No tumor was left after small fragments were removed."]
    )
    return result


def _public_tumor(tumor: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "tumor": tumor["tumor"],
        "volume_ml": round(tumor["volume_ml"], 3),
        "greatest_dimension_mm": round(tumor["greatest_dimension_mm"], 1),
        "size_category": tumor["size_category"],
        **extra,
    }


def _size_sentences(primary: dict[str, Any], organ_word: str) -> list[str]:
    diameter = primary["greatest_dimension_mm"]
    return [
        f"The largest tumor measures {round(diameter, 1)} mm "
        f"({round(diameter / 10, 1)} cm) in greatest dimension, volume "
        f"{round(primary['volume_ml'], 3)} mL.",
        f"By size alone the largest tumor falls in the {primary['size_category']} "
        f"category ({primary['size_wording']}), which applies when the tumor is "
        f"limited to the {organ_word}.",
    ]


def _closing_sentences(
    tumors: list[dict[str, Any]],
    detailed: list[dict[str, Any]],
    not_assessable: tuple[str, ...],
    other_text,
) -> list[str]:
    sentences = []
    if len(detailed) > 1:
        sentences.append(
            "Other counted tumors: "
            + "; ".join(other_text(t) for t in detailed[1:])
            + "."
        )
    if len(tumors) > len(detailed):
        sentences.append(
            f"{len(tumors) - len(detailed)} smaller tumor(s) are counted but not "
            "measured individually."
        )
    sentences.append(
        "Not assessable from segmentations: "
        + "; ".join(not_assessable)
        + ". "
        + OVERLAP_CAUTION
    )
    return sentences


def describe_kidney_staging(lesion_path: Path, organs_path: Path) -> dict[str, Any]:
    """Kidney tumor size, kidney containment, vena cava and adrenal relation.

    organs_path is the TotalSegmentator `total` mask saved by segment_organs
    (kidneys, adrenal glands, inferior vena cava).
    """
    tumors, spacing, voxel_ml, image, ignored = _counted_tumors(lesion_path)
    organs = _load_grid(organs_path, image, lesion_path.name)
    present = _present_labels(organs)
    result = _header("kidney", tumors, ignored)
    result["not_assessable"] = list(KIDNEY_NOT_ASSESSABLE)
    sentences = _opening_sentences(result)
    if not tumors:
        return _no_tumor(result, sentences)

    detailed = [t for t in tumors if "mask" in t]
    public = []
    for tumor in detailed:
        category, wording = size_category(
            tumor["greatest_dimension_mm"], KIDNEY_SIZE_BANDS_MM
        )
        tumor["size_category"], tumor["size_wording"] = category, wording
        window, mask = tumor["window"], tumor["mask"]
        local = organs[window]
        kidneys = {
            side: local == TOTALSEG_IDS[f"kidney_{side}"] for side in ("right", "left")
        }
        # The host kidney holds most of the tumor; with no overlap at all it is
        # the closer kidney, if one is within the search limit.
        overlaps = {side: int((mask & k).sum()) for side, k in kidneys.items()}
        if any(overlaps.values()):
            host = max(overlaps, key=overlaps.get)
        else:
            close = {}
            for side, kidney in kidneys.items():
                distance = _structure_relation(mask, kidney, spacing, voxel_ml)[
                    "min_distance_mm"
                ]
                if distance is not None:
                    close[side] = distance
            host = min(close, key=close.get) if close else None
        tumor["host_side"] = host
        relations = {
            "inferior_vena_cava": _relation(
                mask,
                local == TOTALSEG_IDS["inferior_vena_cava"],
                TOTALSEG_IDS["inferior_vena_cava"] in present,
                spacing,
                voxel_ml,
            )
        }
        extra: dict[str, Any] = {"host_kidney": f"kidney_{host}" if host else None}
        if host:
            tumor["containment"] = _containment(mask, kidneys[host], voxel_ml)
            extra["fraction_inside_host_kidney"] = tumor["containment"]["fraction_inside"]
            extra["outside_host_kidney_ml"] = tumor["containment"]["outside_volume_ml"]
            adrenal_id = TOTALSEG_IDS[f"adrenal_gland_{host}"]
            relations["ipsilateral_adrenal_gland"] = _relation(
                mask, local == adrenal_id, adrenal_id in present, spacing, voxel_ml
            )
        tumor["relations"] = relations
        extra["relations"] = {k: _relation_summary(v) for k, v in relations.items()}
        public.append(_public_tumor(tumor, **extra))
    result["tumors"] = public
    result["tumors_not_detailed"] = len(tumors) - len(detailed)

    primary = detailed[0]
    host = primary["host_side"]
    ivc = primary["relations"]["inferior_vena_cava"]
    adrenal = primary["relations"].get("ipsilateral_adrenal_gland")
    result.update(
        largest_tumor_greatest_dimension_mm=round(primary["greatest_dimension_mm"], 1),
        size_based_t_category=primary["size_category"],
        host_kidney=f"kidney_{host}" if host else None,
        overlaps_inferior_vena_cava=ivc["overlaps"],
        overlaps_ipsilateral_adrenal_gland=bool(adrenal and adrenal["overlaps"]),
        any_tumor_overlaps_inferior_vena_cava=any(
            t["relations"]["inferior_vena_cava"]["overlaps"] for t in detailed
        ),
        any_tumor_overlaps_ipsilateral_adrenal_gland=any(
            t["relations"].get("ipsilateral_adrenal_gland", {}).get("overlaps", False)
            for t in detailed
        ),
    )

    sentences.extend(_size_sentences(primary, "kidney"))
    if host:
        contained = primary["containment"]
        percent = round(contained["fraction_inside"] * 100, 1)
        sentences.append(
            f"The largest tumor is in the {host} kidney: {percent}% of it lies "
            f"inside the {host} kidney segmentation and {contained['outside_volume_ml']} "
            "mL lies outside it. Tumor outside the kidney mask can be an "
            "exophytic part, extension beyond the kidney, or a segmentation "
            "boundary difference; this analysis cannot tell which."
        )
        sentences.append(_relation_sentence(f"ipsilateral ({host}) adrenal gland", adrenal))
    else:
        sentences.append(
            "The largest tumor is not inside or within "
            f"{STAGING_DISTANCE_LIMIT_MM:.0f} mm of either kidney segmentation, so "
            "its kidney and adrenal relation cannot be stated."
        )
    sentences.append(_relation_sentence("inferior vena cava", ivc))
    sentences.extend(
        _closing_sentences(
            tumors,
            detailed,
            KIDNEY_NOT_ASSESSABLE,
            lambda t: (
                f"{round(t['greatest_dimension_mm'], 1)} mm "
                f"({t['size_category']} size) in "
                f"{'kidney_' + t['host_side'] if t['host_side'] else 'no nearby kidney'}"
            ),
        )
    )
    result["information"] = " ".join(sentences)
    return result


def describe_pancreas_staging(
    lesion_path: Path, organs_path: Path, parts_path: Path
) -> dict[str, Any]:
    """Pancreatic tumor size, pancreas containment, and celiac trunk relation.

    organs_path is the TotalSegmentator `total` mask (pancreas); parts_path is
    the organ-model mask (head, body, tail, celiac trunk). The pancreas is the
    union of the whole-pancreas mask and the three parts, so a part the other
    model missed still counts as pancreas.
    """
    tumors, spacing, voxel_ml, image, ignored = _counted_tumors(lesion_path)
    organs = _load_grid(organs_path, image, lesion_path.name)
    parts = _load_grid(parts_path, image, lesion_path.name)
    celiac_found = bool(CELIAC_TRUNK_LABELS.keys() & _present_labels(parts))
    result = _header("pancreas", tumors, ignored)
    result["not_assessable"] = list(PANCREAS_NOT_ASSESSABLE)
    sentences = _opening_sentences(result)
    if not tumors:
        return _no_tumor(result, sentences)

    detailed = [t for t in tumors if "mask" in t]
    public = []
    for tumor in detailed:
        category, wording = size_category(
            tumor["greatest_dimension_mm"], PANCREAS_SIZE_BANDS_MM
        )
        tumor["size_category"], tumor["size_wording"] = category, wording
        window, mask = tumor["window"], tumor["mask"]
        pancreas = (organs[window] == TOTALSEG_IDS["pancreas"]) | np.isin(
            parts[window], list(PANCREAS_PART_LABELS)
        )
        celiac = np.isin(parts[window], list(CELIAC_TRUNK_LABELS))
        tumor["containment"] = _containment(mask, pancreas, voxel_ml)
        tumor["relations"] = {
            "celiac_trunk": _relation(mask, celiac, celiac_found, spacing, voxel_ml)
        }
        public.append(
            _public_tumor(
                tumor,
                fraction_inside_pancreas=tumor["containment"]["fraction_inside"],
                outside_pancreas_ml=tumor["containment"]["outside_volume_ml"],
                relations={
                    k: _relation_summary(v) for k, v in tumor["relations"].items()
                },
            )
        )
    result["tumors"] = public
    result["tumors_not_detailed"] = len(tumors) - len(detailed)

    primary = detailed[0]
    contained = primary["containment"]
    celiac_relation = primary["relations"]["celiac_trunk"]
    result.update(
        largest_tumor_greatest_dimension_mm=round(primary["greatest_dimension_mm"], 1),
        size_based_t_category=primary["size_category"],
        largest_tumor_fraction_inside_pancreas=contained["fraction_inside"],
        overlaps_celiac_trunk=celiac_relation["overlaps"],
        any_tumor_overlaps_celiac_trunk=any(
            t["relations"]["celiac_trunk"]["overlaps"] for t in detailed
        ),
    )

    sentences.extend(_size_sentences(primary, "pancreas"))
    percent = round(contained["fraction_inside"] * 100, 1)
    sentences.append(
        f"{percent}% of the largest tumor lies inside the pancreas segmentation "
        f"and {contained['outside_volume_ml']} mL lies outside it. A tumor often "
        "replaces the tissue the pancreas segmentation labels, so tumor outside "
        "the mask is not by itself extension beyond the pancreas (T3)."
    )
    sentences.append(_relation_sentence("celiac trunk", celiac_relation))
    sentences.extend(
        _closing_sentences(
            tumors,
            detailed,
            PANCREAS_NOT_ASSESSABLE,
            lambda t: (
                f"{round(t['greatest_dimension_mm'], 1)} mm "
                f"({t['size_category']} size)"
            ),
        )
    )
    result["information"] = " ".join(sentences)
    return result
