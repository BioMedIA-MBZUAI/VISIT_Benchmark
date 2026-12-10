"""Non-diagnostic CT loading and segmentation-mask measurements."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from cancer_agentic.cancers import (
    CELIAC_TRUNK_LABELS,
    KIDNEY_LESION_LABELS,
    PANCREAS_LESION_LABELS,
    PANCREAS_PART_LABELS,
)


ORGAN_LABELS = {
    1: "aorta",
    2: "gall_bladder",
    3: "kidney_left",
    4: "kidney_right",
    5: "postcava",
    6: "spleen",
    7: "stomach",
    8: "adrenal_gland_left",
    9: "adrenal_gland_right",
    10: "bladder",
    11: "celiac_trunk",
    12: "colon",
    13: "duodenum",
    14: "esophagus",
    15: "femur_left",
    16: "femur_right",
    17: "hepatic_vessel",
    18: "intestine",
    19: "lung_left",
    20: "lung_right",
    21: "portal_vein_and_splenic_vein",
    22: "prostate",
    23: "rectum",
    24: "liver_segment_1",
    25: "liver_segment_2",
    26: "liver_segment_3",
    27: "liver_segment_4",
    28: "liver_segment_5",
    29: "liver_segment_6",
    30: "liver_segment_7",
    31: "liver_segment_8",
    32: "pancreas_head",
    33: "pancreas_body",
    34: "pancreas_tail",
}

# Region-class export value from Dataset225 regions_class_order.
LIVER_LESION_LABEL = 23

# TotalSegmentator task label ids.
LIVER_SEGMENT_LABELS = {
    index: f"liver_segment_{index}" for index in range(1, 9)
}
TOTAL_ORGAN_LABELS = {
    2: "kidney_right",
    3: "kidney_left",
    7: "pancreas",
    5: "liver",
    6: "stomach",
    64: "portal_vein_and_splenic_vein",
}
LIVER_VESSEL_LABELS = {1: "liver_vessels"}
TOTALSEG_LIVER_LESION_LABEL = 1

# Lesion counting: 26-connected components of at least 0.05 mL (a sphere of
# about 4.6 mm) are lesions; smaller fragments are reported but not counted.
MIN_LESION_VOLUME_ML = 0.05
MAX_LISTED_LESIONS = 5
LESION_CONNECTIVITY = ndimage.generate_binary_structure(3, 3)

# Scans shorter than this head to foot may cut off the liver.
SHORT_COVERAGE_MM = 250.0
# Distances to a structure are only searched within this range.
STAGING_DISTANCE_LIMIT_MM = 30.0


def _craniocaudal_axis(affine: np.ndarray) -> tuple[int, str]:
    """Array axis that runs head to foot, and the direction its index increases."""
    for axis, code in enumerate(nib.aff2axcodes(affine)):
        if code in ("S", "I"):
            return axis, code
    raise ValueError("The image has no superior-inferior axis.")


def _scan_edge_contact(structure: np.ndarray, affine: np.ndarray) -> list[str]:
    """Which head-to-foot scan edges a structure touches."""
    axis, code = _craniocaudal_axis(affine)
    low_name, high_name = ("inferior", "superior") if code == "S" else ("superior", "inferior")
    edges = []
    if np.take(structure, 0, axis=axis).any():
        edges.append(low_name)
    if np.take(structure, structure.shape[axis] - 1, axis=axis).any():
        edges.append(high_name)
    return sorted(edges)


def _scan_coverage(
    mask_path: Path, labels: tuple[int, ...], organ: str
) -> dict[str, Any]:
    """Whether an organ touches a head-to-foot scan edge (so its volume is a lower bound)."""
    image = nib.load(str(mask_path))
    structure = np.isin(np.asarray(image.dataobj), labels)
    edges = _scan_edge_contact(structure, image.affine)
    coverage: dict[str, Any] = {
        f"{organ}_touches_scan_edge": edges,
        f"{organ}_volume_is_lower_bound": bool(edges),
    }
    if edges:
        coverage["coverage_note"] = (
            f"The {organ} reaches the {' and '.join(edges)} edge of the scan, so "
            f"part of it may be outside the scan and the {organ} volume is a "
            "lower bound."
        )
    return coverage


def _liver_scan_coverage(mask_path: Path, labels: tuple[int, ...]) -> dict[str, Any]:
    return _scan_coverage(mask_path, labels, "liver")


def inspect_ct(ct_path: Path, phase: str, organ: str = "liver") -> dict[str, Any]:
    image = nib.load(str(ct_path))
    sample = np.asarray(image.dataobj[::4, ::4, ::2], dtype=np.float32)
    finite = sample[np.isfinite(sample)]
    percentiles = np.percentile(finite, [1, 50, 99]) if finite.size else [0, 0, 0]
    axis, _ = _craniocaudal_axis(image.affine)
    coverage_mm = float(image.shape[axis] * image.header.get_zooms()[axis])
    result: dict[str, Any] = {
        "status": "ok",
        "phase": phase,
        "shape_voxels": list(image.shape[:3]),
        "spacing_mm": [round(float(v), 4) for v in image.header.get_zooms()[:3]],
        "orientation": list(nib.aff2axcodes(image.affine)),
        "craniocaudal_coverage_mm": round(coverage_mm, 1),
        "sampled_hu_percentiles": {
            "p01": round(float(percentiles[0]), 1),
            "median": round(float(percentiles[1]), 1),
            "p99": round(float(percentiles[2]), 1),
        },
        "note": (
            "Volume loaded successfully. Raw intensity statistics are not a "
            "diagnosis; use the segmentation tools for quantitative findings."
        ),
    }
    if coverage_mm < SHORT_COVERAGE_MM:
        result["coverage_warning"] = (
            f"The scan covers only {coverage_mm:.0f} mm head to foot. The {organ} "
            "may be partly outside the scan, so organ volumes can be "
            "underestimates."
        )
    return result


def _volumes_for_labels(
    mask_path: Path,
    labels: dict[int, str],
) -> dict[str, float]:
    image = nib.load(str(mask_path))
    data = np.asarray(image.dataobj)
    voxel_ml = float(np.prod(image.header.get_zooms()[:3])) / 1000.0
    volumes: dict[str, float] = {}
    for label, name in labels.items():
        count = int(np.count_nonzero(data == label))
        if count:
            volumes[name] = round(count * voxel_ml, 2)
    return volumes


def summarize_liver_segments(mask_path: Path) -> dict[str, Any]:
    structures = _volumes_for_labels(mask_path, LIVER_SEGMENT_LABELS)
    liver_ml = round(sum(structures.values()), 2)
    return {
        "status": "ok",
        "mask_path": str(mask_path),
        "liver_volume_ml": liver_ml,
        "structure_volumes_ml": structures,
        "scan_coverage": _liver_scan_coverage(mask_path, tuple(LIVER_SEGMENT_LABELS)),
    }


def locate_overlap(
    lesion_path: Path,
    structure_path: Path,
    labels: dict[int, str],
    *,
    assign_outside_to_nearest: bool = False,
) -> dict[str, Any]:
    """Measure how much of a lesion mask falls inside each labeled structure.

    A tumor often replaces the tissue a segmentation would label, so some lesion
    voxels can lie outside every structure. With assign_outside_to_nearest those
    voxels are also credited to the closest labeled structure (within
    STAGING_DISTANCE_LIMIT_MM), listed separately under `nearest_for_outside`.
    """
    lesion_image = nib.load(str(lesion_path))
    structure_image = nib.load(str(structure_path))
    if lesion_image.shape != structure_image.shape or not np.allclose(
        lesion_image.affine, structure_image.affine, atol=1e-3
    ):
        raise ValueError(
            f"{lesion_path.name} and {structure_path.name} are not on the same grid"
        )
    lesion = np.asanyarray(lesion_image.dataobj) > 0
    structure = np.asanyarray(structure_image.dataobj)
    voxel_ml = float(np.prod(lesion_image.header.get_zooms()[:3])) / 1000.0
    lesion_voxels = int(lesion.sum())
    covered = np.zeros(lesion.shape, dtype=bool)
    locations = []
    for label, name in labels.items():
        overlap = lesion & (structure == label)
        covered |= overlap
        count = int(overlap.sum())
        if count == 0:
            continue
        locations.append(
            {
                "name": name,
                "overlap_voxels": count,
                "overlap_volume_ml": round(count * voxel_ml, 3),
                "fraction_of_lesion": round(count / lesion_voxels, 4) if lesion_voxels else 0.0,
            }
        )
    locations.sort(key=lambda item: item["overlap_voxels"], reverse=True)
    outside_mask = lesion & ~covered
    outside = int(outside_mask.sum())
    result = {
        "status": "ok",
        "lesion_voxels": lesion_voxels,
        "locations": locations,
        "primary_location": locations[0]["name"] if locations else None,
        "outside_segmented_structures_ml": round(outside * voxel_ml, 3),
    }
    if assign_outside_to_nearest:
        nearest = _nearest_structure_volumes(
            outside_mask,
            structure,
            labels,
            tuple(float(v) for v in lesion_image.header.get_zooms()[:3]),
        )
        result["nearest_for_outside"] = [
            {
                "name": name,
                "volume_ml": round(count * voxel_ml, 3),
                "fraction_of_lesion": (
                    round(count / lesion_voxels, 4) if lesion_voxels else 0.0
                ),
            }
            for name, count in nearest
        ]
        if result["primary_location"] is None and nearest:
            result["primary_location"] = nearest[0][0]
            result["primary_location_is_nearest"] = True
    return result


def _nearest_structure_volumes(
    outside: np.ndarray,
    structure: np.ndarray,
    labels: dict[int, str],
    spacing: tuple[float, float, float],
) -> list[tuple[str, int]]:
    """Voxel counts of `outside` voxels by nearest labeled structure, largest first."""
    if not outside.any():
        return []
    labelled = np.isin(structure, list(labels))
    if not labelled.any():
        return []
    box = ndimage.find_objects(outside.astype(np.uint8))[0]
    window = tuple(
        slice(
            max(0, axis_slice.start - int(math.ceil(STAGING_DISTANCE_LIMIT_MM / step))),
            min(size, axis_slice.stop + int(math.ceil(STAGING_DISTANCE_LIMIT_MM / step))),
        )
        for axis_slice, step, size in zip(box, spacing, outside.shape)
    )
    near = labelled[window]
    if not near.any():
        return []
    distance, indices = ndimage.distance_transform_edt(
        ~near, sampling=spacing, return_indices=True
    )
    voxels = outside[window] & (distance <= STAGING_DISTANCE_LIMIT_MM)
    nearest_labels = structure[window][tuple(indices[:, voxels])]
    counts: dict[str, int] = {}
    for label, count in zip(*np.unique(nearest_labels, return_counts=True)):
        name = labels.get(int(label))
        if name:
            counts[name] = counts.get(name, 0) + int(count)
    return sorted(counts.items(), key=lambda item: item[1], reverse=True)


def describe_radiologic_staging(
    lesion_path: Path,
    organs_path: Path,
    vessels_path: Path,
) -> dict[str, Any]:
    """State lesion burden and stomach or vessel relation without assigning a stage."""
    lesions, lesion, spacing, lesion_image = _measure_lesions(lesion_path)
    structures_images = {}
    for path in (organs_path, vessels_path):
        image = nib.load(str(path))
        if lesion_image.shape != image.shape or not np.allclose(
            lesion_image.affine, image.affine, atol=1e-3
        ):
            raise ValueError(
                f"{lesion_path.name} and {path.name} are not on the same grid"
            )
        structures_images[path] = np.asarray(image.dataobj)
    organs = structures_images[organs_path]
    vessels = structures_images[vessels_path]
    structures = {
        "stomach": organs == 6,
        "liver_vessels": vessels == 1,
        "portal_vein_and_splenic_vein": organs == 64,
    }
    display = {
        "stomach": "stomach",
        "liver_vessels": "liver vessels",
        "portal_vein_and_splenic_vein": "portal vein and splenic vein",
    }
    voxel_ml = float(np.prod(spacing)) / 1000.0
    relations = {
        name: _structure_relation(lesion, mask, spacing, voxel_ml)
        for name, mask in structures.items()
    }

    sentences = [
        (
            "This is radiologic information only and is not a cancer stage. "
            "Accurate staging needs pathology, which this CT does not provide."
        ),
        (
            f"Lesion count is {lesions['lesion_count']}. "
            f"Total lesion volume is {lesions['total_lesion_volume_ml']} mL."
        ),
    ]
    if not lesion.any():
        sentences.append("No lesion was left after small fragments were removed.")
    else:
        sentences.extend(
            _relation_sentence(display[name], info) for name, info in relations.items()
        )
        sentences.append(
            "Overlap or closeness on a segmentation does not by itself show "
            "invasion. Intrahepatic tumors often overlap the liver-vessel "
            "segmentation."
        )
    overlaps_portal = relations["portal_vein_and_splenic_vein"]["overlaps"]
    overlaps_liver_vessels = relations["liver_vessels"]["overlaps"]
    return {
        "status": "ok",
        "lesion_count": lesions["lesion_count"],
        "total_lesion_volume_ml": lesions["total_lesion_volume_ml"],
        "overlaps_stomach": relations["stomach"]["overlaps"],
        "overlaps_liver_vessels": overlaps_liver_vessels,
        "overlaps_portal_vein_and_splenic_vein": overlaps_portal,
        "overlaps_vessels": overlaps_portal or overlaps_liver_vessels,
        "structure_relations": relations,
        "information": " ".join(sentences),
    }


def _structure_relation(
    lesion: np.ndarray,
    structure: np.ndarray,
    spacing: tuple[float, float, float],
    voxel_ml: float,
) -> dict[str, Any]:
    """Overlap volume, and the closest distance when there is no overlap."""
    relation: dict[str, Any] = {
        "structure_found": bool(structure.any()),
        "overlaps": False,
        "overlap_volume_ml": 0.0,
        "fraction_of_lesion": 0.0,
        "min_distance_mm": None,
    }
    lesion_voxels = int(lesion.sum())
    if not lesion_voxels or not relation["structure_found"]:
        return relation
    overlap = int((lesion & structure).sum())
    if overlap:
        relation.update(
            overlaps=True,
            overlap_volume_ml=round(overlap * voxel_ml, 3),
            fraction_of_lesion=round(overlap / lesion_voxels, 4),
            min_distance_mm=0.0,
        )
        return relation

    # Search only a window around the lesion so the distance map stays small.
    box = ndimage.find_objects(lesion.astype(np.uint8))[0]
    window = tuple(
        slice(
            max(0, axis_slice.start - int(math.ceil(STAGING_DISTANCE_LIMIT_MM / step))),
            min(size, axis_slice.stop + int(math.ceil(STAGING_DISTANCE_LIMIT_MM / step))),
        )
        for axis_slice, step, size in zip(box, spacing, lesion.shape)
    )
    nearby = structure[window]
    if not nearby.any():
        return relation
    distance = ndimage.distance_transform_edt(~nearby, sampling=spacing)
    closest = float(distance[lesion[window]].min())
    if closest <= STAGING_DISTANCE_LIMIT_MM:
        relation["min_distance_mm"] = round(closest, 1)
    return relation


def _relation_sentence(name: str, info: dict[str, Any]) -> str:
    if not info["structure_found"]:
        return (
            f"The segmentation did not find the {name}, so its relation to "
            "the lesion cannot be assessed."
        )
    if info["overlaps"]:
        percent = round(info["fraction_of_lesion"] * 100, 1)
        return (
            f"The lesion overlaps the {name}: {info['overlap_volume_ml']} mL, "
            f"{percent}% of the lesion."
        )
    if info["min_distance_mm"] is None:
        return (
            f"The lesion does not overlap the {name} and is more than "
            f"{STAGING_DISTANCE_LIMIT_MM:.0f} mm from it."
        )
    return (
        f"The lesion does not overlap the {name}; the closest distance is "
        f"{info['min_distance_mm']} mm."
    )


def summarize_selected_organs(
    total_mask_path: Path,
    liver_vessels_path: Path,
) -> dict[str, Any]:
    """Volumes for the kept total-task labels plus the liver-vessel mask."""
    structures = _volumes_for_labels(total_mask_path, TOTAL_ORGAN_LABELS)
    structures.update(_volumes_for_labels(liver_vessels_path, LIVER_VESSEL_LABELS))
    kidney_ml = round(
        structures.get("kidney_right", 0.0) + structures.get("kidney_left", 0.0),
        2,
    )
    return {
        "status": "ok",
        "total_mask_path": str(total_mask_path),
        "liver_vessels_mask_path": str(liver_vessels_path),
        "liver_volume_ml": structures.get("liver", 0.0),
        "stomach_volume_ml": structures.get("stomach", 0.0),
        "kidney_volume_ml": kidney_ml,
        "pancreas_volume_ml": structures.get("pancreas", 0.0),
        "portal_vein_and_splenic_vein_volume_ml": structures.get(
            "portal_vein_and_splenic_vein", 0.0
        ),
        "liver_vessels_volume_ml": structures.get("liver_vessels", 0.0),
        "structure_volumes_ml": structures,
        "scan_coverage": _liver_scan_coverage(total_mask_path, (5,)),
    }


def summarize_organs(mask_path: Path) -> dict[str, Any]:
    image = nib.load(str(mask_path))
    data = np.asarray(image.dataobj)
    voxel_ml = float(np.prod(image.header.get_zooms()[:3])) / 1000.0
    structures: dict[str, float] = {}
    for label, name in ORGAN_LABELS.items():
        count = int(np.count_nonzero(data == label))
        if count:
            structures[name] = round(count * voxel_ml, 2)

    liver_ml = round(
        sum(volume for name, volume in structures.items() if name.startswith("liver_segment_")),
        2,
    )
    return {
        "status": "ok",
        "mask_path": str(mask_path),
        "liver_volume_ml": liver_ml,
        "structure_volumes_ml": structures,
    }


def _select_lesion_binary(data: np.ndarray) -> tuple[np.ndarray, int]:
    """Pick the liver-lesion voxels, and refuse label values we do not know."""
    labels = {int(value) for value in np.unique(data[data != 0])}
    if not labels or LIVER_LESION_LABEL in labels:
        # nnU-Net region exports write the Dataset225 liver-lesion value.
        selected = LIVER_LESION_LABEL
    elif labels == {TOTALSEG_LIVER_LESION_LABEL}:
        # TotalSegmentator liver_lesions and CancerVerse references are binary.
        selected = TOTALSEG_LIVER_LESION_LABEL
    else:
        raise ValueError(
            f"Unrecognised lesion mask labels {sorted(labels)}; expected a "
            f"binary mask (label {TOTALSEG_LIVER_LESION_LABEL}) or label "
            f"{LIVER_LESION_LABEL}."
        )
    return data == selected, selected


_CORNER_OFFSETS = np.array(
    [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
)


def max_diameter_mm(component: np.ndarray, spacing: tuple[float, float, float]) -> float:
    """Greatest distance between two points of a binary component, in mm.

    The distance is taken between voxel corners, so a single voxel is not zero
    and the result is the true extent of the voxel set. Only the convex hull
    matters, so only surface voxels are used.
    """
    if not component.any():
        return 0.0
    padded = np.pad(component.astype(bool), 1)
    surface = padded & ~ndimage.binary_erosion(padded)
    corners = (np.argwhere(surface)[:, None, :] + _CORNER_OFFSETS[None]).reshape(-1, 3)
    points = np.unique(corners, axis=0) * np.asarray(spacing, dtype=float)
    hull = ConvexHull(points)
    return float(pdist(points[hull.vertices]).max())


def _measure_lesions(
    mask_path: Path,
    *,
    with_max_diameter: bool = False,
) -> tuple[dict[str, Any], np.ndarray, tuple[float, float, float], nib.Nifti1Image]:
    """Summary of lesion components plus the cleaned lesion mask used for them.

    with_max_diameter adds each listed component's greatest dimension (the
    kidney and pancreas staging rules are written in it). The liver output is
    unchanged without it.
    """
    image = nib.load(str(mask_path))
    binary, selected_label = _select_lesion_binary(np.asarray(image.dataobj))
    spacing = tuple(float(v) for v in image.header.get_zooms()[:3])
    voxel_ml = float(np.prod(spacing)) / 1000.0

    labeled, count = ndimage.label(binary, structure=LESION_CONNECTIVITY)
    components: list[dict[str, Any]] = []
    keep = np.zeros(count + 1, dtype=bool)
    ignored_count = 0
    ignored_ml = 0.0
    if count:
        voxel_counts = np.bincount(labeled.ravel(), minlength=count + 1)[1:]
        boxes = ndimage.find_objects(labeled)
        for index in range(count):
            volume_ml = float(voxel_counts[index]) * voxel_ml
            if volume_ml < MIN_LESION_VOLUME_ML:
                ignored_count += 1
                ignored_ml += volume_ml
                continue
            keep[index + 1] = True
            extent_mm = np.array(
                [box.stop - box.start for box in boxes[index]], dtype=float
            ) * np.asarray(spacing)
            equivalent_diameter_mm = 2.0 * (
                (3.0 * volume_ml * 1000.0) / (4.0 * math.pi)
            ) ** (1.0 / 3.0)
            entry = {
                "volume_ml": round(volume_ml, 3),
                "equivalent_diameter_mm": round(float(equivalent_diameter_mm), 1),
                "bbox_extent_mm": [round(float(v), 1) for v in extent_mm],
            }
            if with_max_diameter:
                entry["_box"] = boxes[index]
                entry["_label"] = index + 1
            components.append(entry)
    components.sort(key=lambda item: item["volume_ml"], reverse=True)
    if with_max_diameter:
        # Only the listed components need the (slower) hull measurement.
        for component in components[:MAX_LISTED_LESIONS]:
            crop = labeled[component["_box"]] == component["_label"]
            component["max_diameter_mm"] = round(max_diameter_mm(crop, spacing), 1)
        for component in components:
            component.pop("_box", None)
            component.pop("_label", None)
    for rank, component in enumerate(components, start=1):
        component["component"] = rank
    listed = components[:MAX_LISTED_LESIONS]
    unlisted = components[MAX_LISTED_LESIONS:]
    summary = {
        "status": "ok",
        "mask_path": str(mask_path),
        "liver_lesion_label": int(selected_label),
        "lesion_count": len(components),
        "total_lesion_volume_ml": round(
            sum(item["volume_ml"] for item in components), 3
        ),
        "lesions": listed,
        "lesions_not_listed": len(unlisted),
        "volume_not_listed_ml": round(sum(item["volume_ml"] for item in unlisted), 3),
        "ignored_small_fragments": ignored_count,
        "ignored_small_fragment_volume_ml": round(ignored_ml, 3),
        "counting_rule": (
            f"26-connected components of at least {MIN_LESION_VOLUME_ML} mL "
            "(about 4.6 mm across) are counted; smaller fragments are ignored. "
            f"The largest {MAX_LISTED_LESIONS} are listed."
        ),
        "measurement_note": (
            "Connected-component measurements are automated model outputs and "
            "require radiologist validation."
        ),
    }
    return summary, keep[labeled], spacing, image


def summarize_liver_tumors(mask_path: Path) -> dict[str, Any]:
    return _measure_lesions(mask_path)[0]


def summarize_lesions(mask_path: Path) -> dict[str, Any]:
    """Lesion summary for the kidney and pancreas, with each tumor's greatest dimension."""
    return _measure_lesions(mask_path, with_max_diameter=True)[0]


# ---------------------------------------------------------------------------
# Kidney and pancreas: lesion mask extraction and organ summaries.
# ---------------------------------------------------------------------------

CANCER_LESION_LABELS = {
    "kidney": KIDNEY_LESION_LABELS,
    "pancreas": PANCREAS_LESION_LABELS,
}


def save_binary_mask(
    source_path: Path, labels: tuple[int, ...], output_path: Path
) -> Path:
    """Save the voxels of `source_path` that carry any of `labels` as a 0/1 mask.

    The AbdomenAtlas lesion model writes one multi-organ label map; the agent
    works on one binary lesion mask per cancer. The geometry is copied exactly.
    """
    image = nib.load(str(source_path))
    selected = np.isin(np.asarray(image.dataobj), labels)
    header = image.header.copy()
    header.set_data_dtype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".partial.nii.gz")
    nib.save(
        nib.Nifti1Image(selected.astype(np.uint8), image.affine, header), temporary
    )
    temporary.replace(output_path)
    return output_path


def summarize_kidney_organs(
    total_mask_path: Path, labels: dict[int, str]
) -> dict[str, Any]:
    """Volumes of the saved kidney-task structures (kidneys, adrenals, vena cava)."""
    structures = _volumes_for_labels(total_mask_path, labels)
    right = structures.get("kidney_right", 0.0)
    left = structures.get("kidney_left", 0.0)
    kidney_ids = tuple(
        label for label, name in labels.items() if name.startswith("kidney_")
    )
    result: dict[str, Any] = {
        "status": "ok",
        "total_mask_path": str(total_mask_path),
        "kidney_right_volume_ml": right,
        "kidney_left_volume_ml": left,
        "kidney_volume_ml": round(right + left, 2),
        "structure_volumes_ml": structures,
        "structures_not_found": sorted(
            name for name in labels.values() if name not in structures
        ),
        "scan_coverage": _scan_coverage(total_mask_path, kidney_ids, "kidney"),
    }
    return result


def summarize_pancreas_organs(
    total_mask_path: Path, labels: dict[int, str]
) -> dict[str, Any]:
    """Volumes of the saved pancreas-task structures (pancreas, duodenum, stomach)."""
    structures = _volumes_for_labels(total_mask_path, labels)
    pancreas_ids = tuple(
        label for label, name in labels.items() if name == "pancreas"
    )
    return {
        "status": "ok",
        "total_mask_path": str(total_mask_path),
        "pancreas_volume_ml": structures.get("pancreas", 0.0),
        "structure_volumes_ml": structures,
        "structures_not_found": sorted(
            name for name in labels.values() if name not in structures
        ),
        "scan_coverage": _scan_coverage(total_mask_path, pancreas_ids, "pancreas"),
    }


def summarize_pancreas_parts(organs_mask_path: Path) -> dict[str, Any]:
    """Head, body, and tail volumes (and the celiac trunk) from the organ model."""
    parts = _volumes_for_labels(organs_mask_path, PANCREAS_PART_LABELS)
    celiac = _volumes_for_labels(organs_mask_path, CELIAC_TRUNK_LABELS)
    return {
        "status": "ok",
        "mask_path": str(organs_mask_path),
        "pancreas_volume_ml": round(sum(parts.values()), 2),
        "structure_volumes_ml": parts,
        "parts_not_found": sorted(
            name for name in PANCREAS_PART_LABELS.values() if name not in parts
        ),
        "celiac_trunk_volume_ml": celiac.get("celiac_trunk", 0.0),
        "scan_coverage": _scan_coverage(
            organs_mask_path, tuple(PANCREAS_PART_LABELS), "pancreas"
        ),
    }
