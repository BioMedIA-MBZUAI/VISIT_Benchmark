"""Kidney and pancreas encounters: profiles, prompts, tools, staging, evaluation."""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from cancer_agentic import tools
from cancer_agentic.cancers import (
    CANCER_KEYS,
    KIDNEY_LESION_LABELS,
    PANCREAS_LESION_LABELS,
    PROFILES,
    TOTALSEG_IDS,
    get_profile,
)
from cancer_agentic.config import SETTINGS
from cancer_agentic.context import EncounterContext
from cancer_agentic.dataset import CancerCase, load_cases, parse_age
from cancer_agentic.imaging import (
    locate_overlap,
    max_diameter_mm,
    save_binary_mask,
    summarize_kidney_organs,
    summarize_lesions,
    summarize_pancreas_organs,
    summarize_pancreas_parts,
)
from cancer_agentic.patient import PatientAgent
from cancer_agentic.physician import tool_use_summary
from cancer_agentic.prompts import patient_system_prompt, physician_system_prompt
from cancer_agentic.staging import (
    describe_kidney_staging,
    describe_pancreas_staging,
    size_category,
    KIDNEY_SIZE_BANDS_MM,
    PANCREAS_SIZE_BANDS_MM,
)
from cancer_agentic.tools import available_tool_schemas, execute_tool, tool_schemas

SHAPE = (90, 90, 90)


def save(path: Path, data: np.ndarray, spacing=(1.0, 1.0, 1.0)) -> Path:
    affine = np.diag([*spacing, 1.0])
    nib.save(nib.Nifti1Image(data.astype(np.uint8), affine), path)
    return path


def block(data: np.ndarray, corner, size, value) -> None:
    x, y, z = corner
    a, b, c = size
    data[x : x + a, y : y + b, z : z + c] = value


def case(tmp: Path, cancer: str, age="63") -> CancerCase:
    ct = tmp / "ct.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4)), ct)
    return CancerCase(
        case_id="test",
        age=parse_age(age),
        sex="F",
        phase="portal_venous",
        ct_path=ct,
        reference_report="hidden",
        icd10_code="C64",
        cancer=cancer,
    )


class ProfileTests(unittest.TestCase):

    def test_liver_tool_set_is_unchanged(self) -> None:
        self.assertEqual(
            [s["function"]["name"] for s in tools.TOOL_SCHEMAS],
            [
                "ask_patient", "read_ct_scan", "segment_organs",
                "segment_liver_segments", "locate_tumor_organ",
                "locate_liver_lesion_segment", "reason_abdominal_ct",
                "provide_staging_information", "compute_volumes",
                "segment_liver_lesions", "submit_report",
            ],
        )

    def test_each_cancer_gets_only_its_own_tools(self) -> None:
        names = {k: {s["function"]["name"] for s in tool_schemas(k)} for k in CANCER_KEYS}
        self.assertIn("segment_kidney_lesions", names["kidney"])
        self.assertNotIn("segment_liver_segments", names["kidney"])
        self.assertNotIn("locate_pancreas_lesion_part", names["kidney"])
        self.assertIn("segment_pancreas_parts", names["pancreas"])
        self.assertIn("locate_pancreas_lesion_part", names["pancreas"])
        self.assertNotIn("segment_kidney_lesions", names["pancreas"])
        self.assertNotIn("segment_pancreas_parts", names["liver"])


class PromptAndCohortTests(unittest.TestCase):
    def test_prompts_name_the_right_cancer_and_tools(self) -> None:
        kidney = physician_system_prompt("kidney")
        pancreas = physician_system_prompt("pancreas")
        self.assertIn("Decide which tools the case needs", physician_system_prompt("liver"))
        for prompt in (kidney, pancreas):
            self.assertIn("last action", prompt)
            self.assertIn("Aggregate all of the information", prompt)
            self.assertNotIn("Couinaud", prompt)
            self.assertNotIn("liver", prompt.lower())
        self.assertIn("kidney", kidney)
        self.assertIn("Gerota", kidney)
        self.assertIn("inferior vena cava", kidney)
        self.assertIn("celiac", pancreas)
        self.assertIn("superior mesenteric artery", pancreas)
        self.assertIn("kidney cancer", patient_system_prompt("kidney"))
        self.assertIn("pancreatic cancer", patient_system_prompt("pancreas"))
        self.assertIn("liver cancer", patient_system_prompt("liver"))

    def test_prompts_only_name_tools_that_exist_for_that_cancer(self) -> None:
        for key in ("kidney", "pancreas"):
            prompt = physician_system_prompt(key)
            self.assertNotIn("liver segment", prompt)

    def test_patient_gives_text_ages_and_keeps_to_age_and_sex(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            patient = PatientAgent(case(Path(directory), "kidney", age="above 89"))
            self.assertEqual(
                patient.answer("How old are you, and what is your sex?"),
                "I am above 89 years old. My sex is female.",
            )
            self.assertEqual(
                patient.answer("What did the scan show?"),
                "I can only provide my age and sex.",
            )
            self.assertIn("kidney cancer", patient.system_prompt)
        self.assertEqual(parse_age("85"), 85)
        self.assertEqual(parse_age("above 89"), "above 89")

    def test_kidney_and_pancreas_cohorts_load(self) -> None:
        for cancer, minimum in (("kidney", 30), ("pancreas", 25)):
            profile = get_profile(cancer)
            if not profile.metadata_csv().is_file():
                self.skipTest(f"{cancer} metadata is not on this machine")
            cases = load_cases(cancer=cancer)
            self.assertGreaterEqual(len(cases), minimum)
            self.assertTrue(all(c.cancer == cancer and c.ct_path.is_file() for c in cases))
            self.assertEqual(len({c.case_id for c in cases}), len(cases))


class CohortTests(unittest.TestCase):
    def test_expanded_cohort_is_original_plus_v2_additions(self) -> None:
        from cancer_agentic.dataset import select_cases

        for cancer, n_original in (("liver", 30), ("kidney", 30), ("pancreas", 27)):
            profile = get_profile(cancer)
            if not (profile.metadata_csv().is_file() and profile.additions_csv().is_file()):
                self.skipTest(f"{cancer} metadata is not on this machine")
            original, _ = select_cases(cancer=cancer, cohort="original")
            expanded, _ = select_cases(cancer=cancer, cohort="expanded")
            self.assertEqual(len(original), n_original)
            self.assertFalse(any(c.added for c in original))
            self.assertEqual(expanded[: len(original)], original)
            self.assertTrue(all(c.added for c in expanded[len(original):]))
            self.assertGreater(len(expanded), len(original))
            # The old flags still pick the original cohort.
            cap, limit = {"liver": (150, 30), "kidney": (165, None), "pancreas": (165, None)}[cancer]
            if limit is not None:
                old, _ = select_cases(cancer=cancer, max_voxels_millions=cap, limit=limit)
                self.assertEqual(old, original)


class MeasurementTests(unittest.TestCase):
    def test_max_diameter_is_the_true_extent(self) -> None:
        cube = np.ones((10, 10, 10), dtype=bool)
        self.assertAlmostEqual(max_diameter_mm(cube, (1, 1, 1)), 10 * 3**0.5, places=4)
        slab = np.ones((30, 4, 4), dtype=bool)
        # Longest axis 30 mm; the 4 x 4 end faces add a little diagonal.
        self.assertAlmostEqual(
            max_diameter_mm(slab, (1, 1, 1)), (30**2 + 4**2 + 4**2) ** 0.5, places=4
        )
        # Spacing matters: 10 voxels of 2.5 mm along the long axis.
        rod = np.ones((10, 1, 1), dtype=bool)
        self.assertAlmostEqual(
            max_diameter_mm(rod, (2.5, 1.0, 1.0)), (25**2 + 1 + 1) ** 0.5, places=4
        )
        self.assertEqual(max_diameter_mm(np.zeros((3, 3, 3), dtype=bool), (1, 1, 1)), 0.0)

    def test_binary_lesion_mask_comes_from_the_right_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = np.zeros((20, 20, 20), dtype=np.uint8)
            block(data, (0, 0, 0), (4, 4, 4), 1)    # kidney_right organ, not a tumor
            block(data, (6, 0, 0), (4, 4, 4), 3)    # kidney tumor
            block(data, (12, 0, 0), (4, 4, 4), 10)  # pancreatic tumor
            affine = np.diag([0.8, 0.8, 1.5, 1.0])
            source = root / "tumors.nii.gz"
            nib.save(nib.Nifti1Image(data, affine), source)
            kidney = save_binary_mask(source, KIDNEY_LESION_LABELS, root / "k.nii.gz")
            pancreas = save_binary_mask(source, PANCREAS_LESION_LABELS, root / "p.nii.gz")
            k_img, p_img = nib.load(str(kidney)), nib.load(str(pancreas))
            self.assertEqual(int(np.asarray(k_img.dataobj).sum()), 64)
            self.assertEqual(int(np.asarray(p_img.dataobj).sum()), 64)
            self.assertTrue(np.asarray(k_img.dataobj)[6:10, 0:4, 0:4].all())
            self.assertTrue(np.asarray(p_img.dataobj)[12:16, 0:4, 0:4].all())
            np.testing.assert_allclose(k_img.affine, affine)
            self.assertFalse(list(root.glob("*.partial.nii.gz")))

    def test_lesion_summary_adds_the_greatest_dimension(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lesion = np.zeros(SHAPE, dtype=np.uint8)
            block(lesion, (10, 10, 10), (30, 5, 5), 1)
            block(lesion, (60, 60, 60), (1, 1, 1), 1)  # below the counting volume
            path = save(Path(directory) / "lesion.nii.gz", lesion)
            summary = summarize_lesions(path)
            self.assertEqual(summary["lesion_count"], 1)
            self.assertEqual(summary["ignored_small_fragments"], 1)
            self.assertAlmostEqual(
                summary["lesions"][0]["max_diameter_mm"],
                round((30**2 + 5**2 + 5**2) ** 0.5, 1),
            )

    def test_kidney_and_pancreas_organ_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            total = np.zeros(SHAPE, dtype=np.uint8)
            block(total, (5, 10, 10), (10, 10, 10), TOTALSEG_IDS["kidney_right"])
            block(total, (5, 40, 10), (10, 10, 10), TOTALSEG_IDS["kidney_left"])
            block(total, (30, 10, 10), (5, 5, 5), TOTALSEG_IDS["pancreas"])
            path = save(root / "total.nii.gz", total)
            kidney = summarize_kidney_organs(path, get_profile("kidney").organ_labels)
            self.assertEqual(kidney["kidney_right_volume_ml"], 1.0)
            self.assertEqual(kidney["kidney_left_volume_ml"], 1.0)
            self.assertEqual(kidney["kidney_volume_ml"], 2.0)
            self.assertIn("inferior_vena_cava", kidney["structures_not_found"])
            self.assertNotIn("kidney_right", kidney["structures_not_found"])
            pancreas = summarize_pancreas_organs(path, get_profile("pancreas").organ_labels)
            self.assertEqual(pancreas["pancreas_volume_ml"], 0.12)
            self.assertEqual(sorted(pancreas["structures_not_found"]), ["duodenum", "stomach"])

            parts = np.zeros(SHAPE, dtype=np.uint8)
            block(parts, (10, 10, 10), (10, 10, 10), 32)
            block(parts, (20, 10, 10), (10, 10, 10), 33)
            block(parts, (40, 10, 10), (5, 5, 5), 11)
            summary = summarize_pancreas_parts(save(root / "organs.nii.gz", parts))
            self.assertEqual(summary["structure_volumes_ml"], {"pancreas_head": 1.0, "pancreas_body": 1.0})
            self.assertEqual(summary["parts_not_found"], ["pancreas_tail"])
            self.assertEqual(summary["pancreas_volume_ml"], 2.0)
            self.assertEqual(summary["celiac_trunk_volume_ml"], 0.12)

    def test_nearest_structure_takes_tumor_outside_every_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parts = np.zeros(SHAPE, dtype=np.uint8)
            block(parts, (10, 10, 10), (10, 10, 10), 32)   # head
            block(parts, (20, 10, 10), (10, 10, 10), 34)   # tail
            lesion = np.zeros(SHAPE, dtype=np.uint8)
            block(lesion, (16, 12, 12), (4, 4, 4), 1)       # inside the head only
            block(lesion, (16, 70, 12), (4, 4, 4), 1)       # outside, beyond the 30 mm search
            block(lesion, (24, 22, 12), (2, 2, 2), 1)       # outside, just beside the tail
            parts_path = save(root / "parts.nii.gz", parts)
            lesion_path = save(root / "lesion.nii.gz", lesion)
            labels = {32: "pancreas_head", 34: "pancreas_tail"}
            plain = locate_overlap(lesion_path, parts_path, labels)
            self.assertNotIn("nearest_for_outside", plain)
            nearest = locate_overlap(
                lesion_path, parts_path, labels, assign_outside_to_nearest=True
            )
            self.assertEqual(nearest["primary_location"], "pancreas_head")
            outside = {item["name"]: item["volume_ml"] for item in nearest["nearest_for_outside"]}
            # The 2 x 2 x 2 piece sits next to the tail; the far one is out of reach.
            self.assertEqual(outside, {"pancreas_tail": 0.008})

            only_outside = np.zeros(SHAPE, dtype=np.uint8)
            block(only_outside, (24, 22, 12), (2, 2, 2), 1)
            far = save(root / "far.nii.gz", only_outside)
            result = locate_overlap(far, parts_path, labels, assign_outside_to_nearest=True)
            self.assertEqual(result["primary_location"], "pancreas_tail")
            self.assertTrue(result["primary_location_is_nearest"])


class StagingTests(unittest.TestCase):
    def test_size_bands_follow_the_staging_rules(self) -> None:
        kidney = {d: size_category(d, KIDNEY_SIZE_BANDS_MM)[0] for d in (39.9, 40.0, 40.1, 70.0, 70.1, 100.0, 100.1)}
        self.assertEqual(
            kidney,
            {39.9: "T1a", 40.0: "T1a", 40.1: "T1b", 70.0: "T1b", 70.1: "T2a", 100.0: "T2a", 100.1: "T2b"},
        )
        pancreas = {d: size_category(d, PANCREAS_SIZE_BANDS_MM)[0] for d in (5.0, 20.0, 20.1, 80.0)}
        self.assertEqual(pancreas, {5.0: "T1", 20.0: "T1", 20.1: "T2", 80.0: "T2"})

    def _kidney_masks(self, root: Path, tumor_size, tumor_corner):
        total = np.zeros(SHAPE, dtype=np.uint8)
        block(total, (10, 10, 10), (40, 40, 40), TOTALSEG_IDS["kidney_right"])
        block(total, (10, 60, 10), (20, 20, 20), TOTALSEG_IDS["kidney_left"])
        block(total, (50, 30, 30), (10, 10, 30), TOTALSEG_IDS["inferior_vena_cava"])
        block(total, (25, 40, 50), (6, 6, 6), TOTALSEG_IDS["adrenal_gland_right"])
        block(total, (20, 70, 60), (6, 6, 6), TOTALSEG_IDS["adrenal_gland_left"])
        lesion = np.zeros(SHAPE, dtype=np.uint8)
        block(lesion, tumor_corner, tumor_size, 1)
        return save(root / "lesion.nii.gz", lesion), save(root / "total.nii.gz", total)

    def test_kidney_tumor_inside_the_kidney_far_from_vessels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lesion, total = self._kidney_masks(Path(directory), (30, 10, 10), (15, 15, 15))
            result = describe_kidney_staging(lesion, total)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["lesion_count"], 1)
            self.assertEqual(result["size_based_t_category"], "T1a")
            self.assertAlmostEqual(
                result["largest_tumor_greatest_dimension_mm"],
                round((30**2 + 10**2 + 10**2) ** 0.5, 1),
            )
            self.assertEqual(result["host_kidney"], "kidney_right")
            self.assertEqual(result["tumors"][0]["fraction_inside_host_kidney"], 1.0)
            self.assertFalse(result["overlaps_inferior_vena_cava"])
            self.assertFalse(result["overlaps_ipsilateral_adrenal_gland"])
            text = result["information"]
            self.assertIn("not a cancer stage", text)
            self.assertIn("T1a", text)
            self.assertIn("Gerota", text)
            self.assertIn("diaphragm", text)
            self.assertIn("right kidney", text)
            self.assertNotIn("T1a stage", text)
            self.assertTrue(result["not_assessable"])

    def test_kidney_tumor_reaching_the_vena_cava_and_adrenal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            # A tumor rising out of the top of the right kidney into the right
            # adrenal gland; the vena cava is 17 mm away and the left adrenal is
            # far on the other side.
            lesion, total = self._kidney_masks(Path(directory), (12, 12, 16), (22, 35, 40))
            result = describe_kidney_staging(lesion, total)
            self.assertEqual(result["host_kidney"], "kidney_right")
            self.assertFalse(result["overlaps_inferior_vena_cava"])
            ivc = result["tumors"][0]["relations"]["inferior_vena_cava"]
            self.assertEqual(ivc["min_distance_mm"], 17.0)
            self.assertIn("closest distance is 17.0 mm", result["information"])
            self.assertLess(result["tumors"][0]["fraction_inside_host_kidney"], 1.0)
            self.assertTrue(result["overlaps_ipsilateral_adrenal_gland"])
            self.assertIn("overlaps the ipsilateral (right) adrenal gland", result["information"])
            # Right-sided tumor: the left adrenal gland must not be the one used.
            self.assertEqual(
                result["tumors"][0]["relations"]["ipsilateral_adrenal_gland"]["overlaps"], True
            )

    def test_a_far_structure_is_beyond_the_limit_not_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            total = np.zeros((200, 30, 30), dtype=np.uint8)
            block(total, (0, 5, 5), (60, 20, 20), TOTALSEG_IDS["kidney_right"])
            block(total, (180, 5, 5), (6, 6, 6), TOTALSEG_IDS["inferior_vena_cava"])
            lesion = np.zeros_like(total)
            block(lesion, (10, 10, 10), (8, 8, 8), 1)
            result = describe_kidney_staging(
                save(root / "lesion.nii.gz", lesion), save(root / "total.nii.gz", total)
            )
            text = result["information"]
            self.assertIn(
                "does not overlap the inferior vena cava and is more than 30 mm from it", text
            )
            self.assertNotIn("did not find the inferior vena cava", text)
            # The adrenal gland really is absent from the scan.
            self.assertIn("did not find the ipsilateral (right) adrenal gland", text)
            ivc = result["tumors"][0]["relations"]["inferior_vena_cava"]
            self.assertTrue(ivc["structure_found"])
            self.assertIsNone(ivc["min_distance_mm"])

    def test_kidney_tumor_outside_both_kidneys_has_no_host(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            total = np.zeros((200, 20, 20), dtype=np.uint8)
            block(total, (0, 5, 5), (5, 5, 5), TOTALSEG_IDS["kidney_right"])
            lesion = np.zeros_like(total)
            block(lesion, (150, 5, 5), (6, 6, 6), 1)
            result = describe_kidney_staging(
                save(root / "lesion.nii.gz", lesion), save(root / "total.nii.gz", total)
            )
            self.assertIsNone(result["host_kidney"])
            self.assertNotIn("ipsilateral_adrenal_gland", result["tumors"][0]["relations"])
            self.assertIn("cannot be stated", result["information"])

    def test_large_kidney_tumor_is_t2b_size_and_other_tumors_are_listed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            total = np.zeros((130, 60, 60), dtype=np.uint8)
            block(total, (0, 0, 0), (130, 60, 60), TOTALSEG_IDS["kidney_left"])
            lesion = np.zeros_like(total)
            block(lesion, (5, 5, 5), (110, 5, 5), 1)
            block(lesion, (5, 30, 30), (6, 6, 6), 1)
            result = describe_kidney_staging(
                save(root / "lesion.nii.gz", lesion), save(root / "total.nii.gz", total)
            )
            self.assertEqual(result["lesion_count"], 2)
            self.assertEqual(result["size_based_t_category"], "T2b")
            self.assertEqual(result["host_kidney"], "kidney_left")
            self.assertIn("Other counted tumors", result["information"])
            self.assertEqual(len(result["tumors"]), 2)

    def test_no_tumor_gives_a_plain_statement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lesion = np.zeros(SHAPE, dtype=np.uint8)
            total = np.zeros(SHAPE, dtype=np.uint8)
            lp, tp = save(root / "l.nii.gz", lesion), save(root / "t.nii.gz", total)
            kidney = describe_kidney_staging(lp, tp)
            self.assertEqual(kidney["lesion_count"], 0)
            self.assertIn("No tumor was left", kidney["information"])
            pancreas = describe_pancreas_staging(lp, tp, tp)
            self.assertEqual(pancreas["lesion_count"], 0)
            self.assertIn("No tumor was left", pancreas["information"])

    def _pancreas_masks(self, root: Path, tumor_size, tumor_corner):
        total = np.zeros(SHAPE, dtype=np.uint8)
        block(total, (10, 10, 10), (40, 12, 12), TOTALSEG_IDS["pancreas"])
        parts = np.zeros(SHAPE, dtype=np.uint8)
        block(parts, (10, 10, 10), (14, 12, 12), 32)
        block(parts, (24, 10, 10), (14, 12, 12), 33)
        block(parts, (38, 10, 10), (12, 12, 12), 34)
        block(parts, (30, 30, 10), (4, 4, 14), 11)   # celiac trunk
        lesion = np.zeros(SHAPE, dtype=np.uint8)
        block(lesion, tumor_corner, tumor_size, 1)
        return (
            save(root / "lesion.nii.gz", lesion),
            save(root / "total.nii.gz", total),
            save(root / "parts.nii.gz", parts),
        )

    def test_pancreas_small_tumor_inside_pancreas(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lesion, total, parts = self._pancreas_masks(Path(directory), (8, 8, 8), (15, 12, 12))
            result = describe_pancreas_staging(lesion, total, parts)
            self.assertEqual(result["size_based_t_category"], "T1")
            self.assertEqual(result["largest_tumor_fraction_inside_pancreas"], 1.0)
            self.assertFalse(result["overlaps_celiac_trunk"])
            text = result["information"]
            self.assertIn("T1", text)
            self.assertIn("superior mesenteric artery", text)
            self.assertIn("celiac trunk", text)
            self.assertIn("not a cancer stage", text)

    def test_pancreas_tumor_over_2cm_outside_the_mask_touching_the_celiac_trunk(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lesion, total, parts = self._pancreas_masks(Path(directory), (14, 14, 14), (28, 24, 10))
            result = describe_pancreas_staging(lesion, total, parts)
            self.assertEqual(result["size_based_t_category"], "T2")
            self.assertLess(result["largest_tumor_fraction_inside_pancreas"], 0.5)
            self.assertTrue(result["overlaps_celiac_trunk"])
            self.assertTrue(result["any_tumor_overlaps_celiac_trunk"])
            self.assertIn("overlaps the celiac trunk", result["information"])
            self.assertIn("not by itself extension beyond the pancreas", result["information"])

    def test_pancreas_without_a_celiac_mask_says_it_was_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lesion, total, parts = self._pancreas_masks(root, (8, 8, 8), (15, 12, 12))
            parts_data = np.asarray(nib.load(str(parts)).dataobj).copy()
            parts_data[parts_data == 11] = 0
            save(parts, parts_data)
            result = describe_pancreas_staging(lesion, total, parts)
            self.assertFalse(result["overlaps_celiac_trunk"])
            self.assertIn("did not find the celiac trunk", result["information"])

    def test_misaligned_masks_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lesion = save(root / "l.nii.gz", np.zeros(SHAPE, dtype=np.uint8))
            other = save(root / "o.nii.gz", np.zeros((50, 50, 50), dtype=np.uint8))
            with self.assertRaises(ValueError):
                describe_kidney_staging(lesion, other)


NV_REPORT = {"status": "ok", "report": "Reasoning report text."}


class EncounterTests(unittest.TestCase):
    """Tool wiring with the heavy models replaced by synthetic masks."""

    def _kidney_files(self, root: Path) -> dict[str, Path]:
        folder = root / "segmentations" / "test"
        folder.mkdir(parents=True)
        total = np.zeros(SHAPE, dtype=np.uint8)
        block(total, (10, 10, 10), (40, 40, 40), TOTALSEG_IDS["kidney_right"])
        block(total, (10, 60, 10), (20, 20, 20), TOTALSEG_IDS["kidney_left"])
        block(total, (60, 10, 10), (10, 10, 30), TOTALSEG_IDS["inferior_vena_cava"])
        tumors = np.zeros(SHAPE, dtype=np.uint8)
        block(tumors, (15, 15, 15), (20, 12, 12), 3)
        block(tumors, (70, 70, 70), (3, 3, 3), 10)   # a pancreatic tumor: ignored for kidney
        return {
            "total": save(folder / "kidney_organs_total.nii.gz", total),
            "tumors": save(folder / "tumors.nii.gz", tumors),
        }

    def _pancreas_files(self, root: Path) -> dict[str, Path]:
        folder = root / "segmentations" / "test"
        folder.mkdir(parents=True)
        total = np.zeros(SHAPE, dtype=np.uint8)
        block(total, (10, 10, 10), (40, 12, 12), TOTALSEG_IDS["pancreas"])
        parts = np.zeros(SHAPE, dtype=np.uint8)
        block(parts, (10, 10, 10), (14, 12, 12), 32)
        block(parts, (24, 10, 10), (14, 12, 12), 33)
        block(parts, (38, 10, 10), (12, 12, 12), 34)
        block(parts, (30, 30, 10), (4, 4, 14), 11)
        tumors = np.zeros(SHAPE, dtype=np.uint8)
        block(tumors, (14, 12, 12), (8, 8, 8), 10)
        block(tumors, (70, 70, 70), (4, 4, 4), 3)    # a kidney tumor: ignored for pancreas
        return {
            "total": save(folder / "pancreas_organs_total.nii.gz", total),
            "parts": save(folder / "organs.nii.gz", parts),
            "tumors": save(folder / "tumors.nii.gz", tumors),
        }

    def test_a_kidney_encounter_cannot_call_liver_or_pancreas_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(case(Path(directory), "kidney"))
            for name in ("segment_liver_segments", "segment_pancreas_parts", "locate_liver_lesion_segment"):
                result = execute_tool(ctx, name)
                self.assertEqual(result["status"], "error")
                self.assertIn("Unknown tool", result["error"])
            offered = {s["function"]["name"] for s in available_tool_schemas(ctx)}
            self.assertIn("segment_kidney_lesions", offered)
            self.assertNotIn("segment_liver_lesions", offered)

    def test_kidney_tools_ask_for_missing_steps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(case(Path(directory), "kidney"))
            early = execute_tool(ctx, "segment_kidney_lesions")
            self.assertEqual(early["message"], "CT reading is needed.")
            for name in ("compute_volumes", "locate_tumor_organ", "provide_staging_information"):
                result = execute_tool(ctx, name)
                self.assertEqual(result["status"], "needs_input")
                self.assertIn("Organ segmentation is needed.", result["message"])
                self.assertIn("Lesion segmentation is needed.", result["message"])

    def test_a_tool_called_with_unknown_arguments_returns_an_error_not_a_crash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(case(Path(directory), "pancreas"))
            result = execute_tool(ctx, "locate_pancreas_lesion_part", {"part": "head"})
            self.assertEqual(result["status"], "error")
            self.assertIn("Invalid arguments", result["error"])
            self.assertEqual(ctx.state.tool_log[-1]["tool"], "locate_pancreas_lesion_part")

    def test_pancreas_tools_ask_for_missing_steps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(case(Path(directory), "pancreas"))
            self.assertEqual(execute_tool(ctx, "segment_pancreas_parts")["message"], "CT reading is needed.")
            staging = execute_tool(ctx, "provide_staging_information")
            for message in (
                "Organ segmentation is needed.",
                "Pancreas part segmentation is needed.",
                "Lesion segmentation is needed.",
            ):
                self.assertIn(message, staging["message"])
            located = execute_tool(ctx, "locate_pancreas_lesion_part")
            self.assertIn("Pancreas part segmentation is needed.", located["message"])
            volumes = execute_tool(ctx, "compute_volumes")
            self.assertIn("Pancreas part segmentation is needed.", volumes["message"])


    def test_reference_mask_mode_reads_the_cancer_specific_reference(self) -> None:
        for cancer, name in (("kidney", "kidney_lesion.nii.gz"), ("pancreas", "pancreatic_lesion.nii.gz")):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ctx = EncounterContext(case(root, cancer), use_reference_masks=True)
                execute_tool(ctx, "read_ct_scan")
                missing = execute_tool(ctx, f"segment_{cancer}_lesions")
                self.assertEqual(missing["status"], "error")
                self.assertIn(name, missing["error"])
                folder = root / "segmentations"
                folder.mkdir()
                reference = np.zeros(SHAPE, dtype=np.uint8)
                block(reference, (10, 10, 10), (10, 10, 10), 1)
                save(folder / name, reference)
                ok = execute_tool(ctx, f"segment_{cancer}_lesions")
                self.assertEqual(ok["status"], "ok")
                self.assertEqual(ok["source"], "reference_mask_pipeline_test_only")
                self.assertEqual(ok["lesion_count"], 1)

    def test_failed_lesion_model_can_be_retried_then_is_withdrawn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ctx = EncounterContext(case(root, "kidney"))
            execute_tool(ctx, "read_ct_scan")
            with patch.object(tools, "run_segmentation", side_effect=RuntimeError("boom")):
                first = execute_tool(ctx, "segment_kidney_lesions")
                self.assertEqual(first["status"], "error")
                self.assertFalse(ctx.state.lesions_segmented)
                self.assertIn(
                    "segment_kidney_lesions",
                    {s["function"]["name"] for s in available_tool_schemas(ctx)},
                )
                execute_tool(ctx, "segment_kidney_lesions")
            self.assertNotIn(
                "segment_kidney_lesions",
                {s["function"]["name"] for s in available_tool_schemas(ctx)},
            )

    def test_short_scan_warning_names_the_cancer_organ(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(case(Path(directory), "kidney"))
            self.assertIn("kidneys", execute_tool(ctx, "read_ct_scan")["coverage_warning"])


class HostedModelPresetTests(unittest.TestCase):
    def test_qwen_request_is_unchanged_and_hosted_models_omit_temperature(self) -> None:
        import argparse
        import json
        import os
        from unittest.mock import patch

        from cancer_agentic.model_presets import apply_llm_preset
        from cancer_agentic.physician import completion_kwargs

        with patch.dict(os.environ, {"QWEN_REASONING_EFFORT": ""}):
            qwen = completion_kwargs("Qwen/Qwen3.8-27B", [], [], None)
        self.assertEqual(qwen["temperature"], 0)
        self.assertEqual(qwen["extra_body"], {"reasoning_effort": "low"})
        with patch.dict(os.environ, {"QWEN_REASONING_EFFORT": "default"}):
            self.assertNotIn("extra_body", completion_kwargs("Qwen/Qwen3.8-27B", [], [], None))
        self.assertNotIn("max_completion_tokens", qwen)

        args = argparse.Namespace(llm="gpt-6.1-sol")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key", "GPT_REASONING_EFFORT": ""}):
            apply_llm_preset(args)
        self.assertEqual(args.base_url, "https://api.openai.com/v1")
        self.assertNotIn("api_key", json.dumps({k: args.call_options[k] for k in ("model", "extra_body")}))
        self.assertTrue(args.call_options["use_responses"])
        self.assertEqual(args.call_options["reasoning_effort"], "low")
        body = completion_kwargs(args.model, [], [], args.call_options)
        self.assertNotIn("temperature", body)

        claude_args = argparse.Namespace(llm="claude-opus-5-5")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-test-key"}):
            apply_llm_preset(claude_args)
        claude_body = completion_kwargs(claude_args.model, [], [], claude_args.call_options)
        self.assertEqual(claude_args.base_url, "https://api.anthropic.com/v1")
        self.assertNotIn("temperature", claude_body)
        self.assertNotIn("extra_body", claude_body)

        sonnet_args = argparse.Namespace(llm="claude-sonnet-5-5")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-test-key", "CLAUDE_EFFORT": ""}):
            apply_llm_preset(sonnet_args)
        sonnet_body = completion_kwargs(sonnet_args.model, [], [], sonnet_args.call_options)
        self.assertEqual(sonnet_args.model, "claude-sonnet-5-5")
        self.assertEqual(sonnet_args.base_url, "https://api.anthropic.com/v1")
        self.assertNotIn("temperature", sonnet_body)
        self.assertNotIn("extra_body", sonnet_body)
        # Unset effort now defaults to low on the Messages API, for Opus too.
        self.assertEqual(sonnet_args.call_options["claude_effort"], "low")
        opus_args = argparse.Namespace(llm="claude-opus-5-5")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-test-key", "CLAUDE_EFFORT": ""}):
            apply_llm_preset(opus_args)
        self.assertEqual(opus_args.call_options["claude_effort"], "low")

        compat_args = argparse.Namespace(llm="claude-sonnet-5-5")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-test-key", "CLAUDE_EFFORT": "default"}):
            apply_llm_preset(compat_args)
        self.assertNotIn("claude_effort", compat_args.call_options)

        for preset, model_id in (("gemini-4-argon", "gemini-4-argon"), ("gemini-3.8-flash", "gemini-3.8-flash")):
            gem_args = argparse.Namespace(llm=preset)
            with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-test-key", "GEMINI_REASONING_EFFORT": "",
                                         "GEMINI_ARGON_MODEL": "", "GEMINI_FLASH_MODEL": ""}):
                apply_llm_preset(gem_args)
            gem_body = completion_kwargs(gem_args.model, [], [], gem_args.call_options)
            self.assertEqual(gem_args.model, model_id)
            self.assertIn("generativelanguage.googleapis.com", gem_args.base_url)
            self.assertNotIn("temperature", gem_body)
            self.assertEqual(gem_body["extra_body"], {"reasoning_effort": "low"})
        no_key = argparse.Namespace(llm="gemini-3.8-flash")
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaises(SystemExit):
                apply_llm_preset(no_key)

        low_args = argparse.Namespace(llm="claude-sonnet-5-5")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-test-key", "CLAUDE_EFFORT": "low"}):
            apply_llm_preset(low_args)
        self.assertEqual(low_args.call_options["claude_effort"], "low")

        missing = argparse.Namespace(llm="gpt-6.1-sol")
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaises(SystemExit):
                apply_llm_preset(missing)

    def test_terra_tool_calls_use_the_responses_api(self) -> None:
        import argparse
        import os
        from types import SimpleNamespace
        from unittest.mock import patch

        from cancer_agentic.model_presets import apply_llm_preset
        from cancer_agentic.physician import run_llm_physician

        args = argparse.Namespace(llm="gpt-6.1-terra")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key", "GPT_REASONING_EFFORT": "none"}):
            apply_llm_preset(args)
        self.assertTrue(args.call_options["use_responses"])
        self.assertEqual(args.model, "gpt-6.1-terra")
        self.assertEqual(args.call_options["reasoning_effort"], "none")
        self.assertNotIn("temperature", {})

        terra_default = argparse.Namespace(llm="gpt-6.1-terra")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key"}, clear=False):
            os.environ.pop("GPT_REASONING_EFFORT", None)
            apply_llm_preset(terra_default)
        self.assertEqual(terra_default.call_options["reasoning_effort"], "low")

        sol = argparse.Namespace(llm="gpt-6.1-sol")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key"}, clear=False):
            os.environ.pop("GPT_REASONING_EFFORT", None)
            apply_llm_preset(sol)
        self.assertTrue(sol.call_options["use_responses"])
        self.assertEqual(sol.model, "gpt-6.1-sol")
        self.assertEqual(sol.call_options["reasoning_effort"], "low")

        astra = argparse.Namespace(llm="gpt-6-astra")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key"}, clear=False):
            os.environ.pop("GPT_REASONING_EFFORT", None)
            apply_llm_preset(astra)
        self.assertTrue(astra.call_options["use_responses"])
        self.assertEqual(astra.model, "gpt-6-astra")
        self.assertEqual(astra.call_options["reasoning_effort"], "low")

        created = []

        class Responses:
            def create(self, **kwargs):
                created.append(kwargs)
                if len(created) == 1:
                    output = [{
                        "type": "function_call", "call_id": "c1",
                        "name": "read_ct_scan", "arguments": "{}",
                    }]
                else:
                    output = [{
                        "type": "function_call", "call_id": "c2",
                        "name": "submit_report", "arguments": '{"report": "done"}',
                    }]
                return SimpleNamespace(
                    id=f"resp_{len(created)}",
                    output_text=None,
                    usage=SimpleNamespace(input_tokens=10, output_tokens=4, total_tokens=14),
                    model_dump=lambda: {
                        "id": f"resp_{len(created)}",
                        "output": output,
                        "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
                    },
                )

        client = SimpleNamespace(responses=Responses(), chat=SimpleNamespace(completions=None))
        ctx = SimpleNamespace(
            cancer="liver",
            profile=SimpleNamespace(noun="liver cancer"),
            case=SimpleNamespace(case_id="CV_1"),
            state=SimpleNamespace(tool_log=[], submitted=False, report="done"),
            elapsed_seconds=lambda: 0.0,
        )

        def fake_execute(context, name, arguments):
            result = {"status": "ok"}
            context.state.tool_log.append({"tool": name, "arguments": arguments, "result": result})
            if name == "submit_report":
                context.state.submitted = True
            return result

        with patch("cancer_agentic.physician.OpenAI", return_value=client), \
             patch("cancer_agentic.physician.execute_tool", fake_execute):
            result = run_llm_physician(
                ctx, model=args.model, base_url=args.base_url, api_key=args.api_key,
                call_options=args.call_options,
            )
        self.assertEqual(len(created), 2)
        self.assertEqual(created[0]["reasoning"], {"effort": "none"})
        self.assertNotIn("previous_response_id", created[0])
        self.assertEqual(created[1]["previous_response_id"], "resp_1")
        self.assertEqual(created[1]["input"][0]["type"], "function_call_output")
        self.assertTrue(result["submitted"])
        self.assertEqual(result["token_usage"]["total_tokens"], 28)
        self.assertEqual(result["token_usage"]["calls"], 2)


class KidneyTier2Tests(unittest.TestCase):
    def judge(self, replies):
        from cancer_agentic.evaluation.judge import JudgeConfig, LLMJudge
        from tests.test_evaluation import FakeClient

        client = FakeClient(replies)
        seen: list[list[dict]] = []
        original = client.create

        def create(**kwargs):
            seen.append(kwargs["messages"])
            return original(**kwargs)

        client.create = create
        return LLMJudge(JudgeConfig(name="j", model="m"), None, client=client), seen

    def reply(self, **stated) -> str:
        import json

        from cancer_agentic.evaluation.schema import get_schema

        fields = {}
        for key in get_schema("kidney").field_keys:
            spec = stated.get(key)
            fields[key] = (
                {"stated": True, "value": spec[0], "assessable_from_single_ct": spec[1],
                 "evidence": spec[0]}
                if spec else {"stated": False, "value": "", "assessable_from_single_ct": False,
                              "evidence": ""}
            )
        return json.dumps({"reference_type": "diagnostic_imaging_report", "fields": fields})

    def test_liver_prompts_are_byte_identical_so_cached_judgements_stay_valid(self) -> None:
        import hashlib

        from cancer_agentic.evaluation import tier2

        digest = lambda text: hashlib.sha256(text.encode()).hexdigest()  # noqa: E731
        self.assertEqual(
            digest(tier2.EXTRACTION_SYSTEM),
            "0a3510532539480c95bf8bbeff70d58565a799b3c6fd5f4fc6a1c6578ed881ea",
        )
        self.assertEqual(
            digest(tier2.JUDGE_SYSTEM),
            "331d309788d0ca1e52b7197b3fa62fc3a6d31cb54e42aaac757810c203975385",
        )

    def test_kidney_schema_is_kidney_specific(self) -> None:
        from cancer_agentic.evaluation.schema import get_schema

        schema = get_schema("kidney")
        self.assertIn("lesion_side", schema.field_keys)
        self.assertIn("renal_vein_ivc_involvement", schema.field_keys)
        self.assertNotIn("ascites", schema.field_keys)
        self.assertTrue(set(schema.core_fields) <= set(schema.field_keys))
        with self.assertRaises(ValueError):
            get_schema("stomach")

    def test_kidney_prompts_use_kidney_wording_and_rules(self) -> None:
        from cancer_agentic.evaluation import tier2

        extraction = tier2.extraction_system("kidney")
        self.assertIn("kidney cancer", extraction)
        self.assertNotIn("extrahepatic", extraction)
        judge = tier2.judge_system("kidney")
        self.assertIn("The side (right or left) must match", judge)
        self.assertNotIn("Couinaud", judge)
        self.assertIn("lesion_side", tier2.extraction_user_prompt("r", "kidney"))
        self.assertNotIn("lesion_side", tier2.extraction_user_prompt("r"))

    def test_kidney_extraction_judging_and_validation(self) -> None:
        import json

        from cancer_agentic.evaluation import tier2

        reply = self.reply(
            lesion_side=("left", True),
            stage_category=("T1a N0 M0", True),
            nodal_or_distant_disease=("no lymph nodes", True),
            other_renal_findings=("ureterolithiasis, needs earlier scan", False),
        )
        judge, seen = self.judge([reply])
        entry = tier2.extract_reference(judge, "report", "kidney")
        self.assertTrue(entry["usable"])
        self.assertEqual(entry["scorable_fields"], ["lesion_side", "stage_category",
                                                    "nodal_or_distant_disease"])
        self.assertIn("kidney cancer", seen[0][0]["content"])

        # A liver-shaped answer is rejected for kidney (and retried).
        liver_shaped = json.dumps({"reference_type": "other", "fields": {
            "ascites": {"stated": False}}})
        self.assertIn("lesion_presence", tier2.validate_extraction(json.loads(liver_shaped), "kidney"))

        verdicts = json.dumps({"verdicts": [
            {"key": k, "verdict": "supported", "candidate_evidence": "", "reason": ""}
            for k in entry["scorable_fields"]
        ]})
        judge, seen = self.judge([verdicts])
        result = tier2.judge_candidate(judge, entry, "candidate", "kidney")
        self.assertEqual([v["key"] for v in result], entry["scorable_fields"])
        self.assertIn("does not overlap", seen[0][0]["content"])
        self.assertIn("lesion_side", seen[0][1]["content"])

    def test_pancreas_schema_prompts_and_cli_choices(self) -> None:
        from cancer_agentic.evaluation import tier2
        from cancer_agentic.evaluation.schema import SCHEMAS, get_schema

        self.assertEqual(set(SCHEMAS), set(CANCER_KEYS))
        schema = get_schema("pancreas")
        self.assertIn("ductal_dilatation", schema.field_keys)
        self.assertNotIn("lesion_side", schema.field_keys)
        self.assertNotIn("ascites", schema.field_keys)
        self.assertTrue(set(schema.core_fields) <= set(schema.field_keys))
        extraction = tier2.extraction_system("pancreas")
        self.assertIn("pancreatic cancer", extraction)
        self.assertNotIn("extrahepatic", extraction)
        judge = tier2.judge_system("pancreas")
        self.assertIn("uncinate process counts as the head", judge)
        self.assertNotIn("Couinaud", judge)
        self.assertIn("ductal_dilatation", tier2.extraction_user_prompt("r", "pancreas"))


if __name__ == "__main__":
    unittest.main()
