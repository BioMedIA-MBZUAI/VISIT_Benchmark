from __future__ import annotations

import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from cancer_agentic.config import SETTINGS
from cancer_agentic.context import EncounterContext
from cancer_agentic.dataset import CancerCase, load_cases
from cancer_agentic.imaging import (
    LIVER_SEGMENT_LABELS,
    TOTAL_ORGAN_LABELS,
    describe_radiologic_staging,
    locate_overlap,
    summarize_liver_segments,
    summarize_liver_tumors,
    summarize_selected_organs,
)
from cancer_agentic.patient import PatientAgent
from cancer_agentic.physician import tool_use_summary
from cancer_agentic.prompts import physician_system_prompt
from cancer_agentic.segmentation import SegmentationTimeout, run_command
from cancer_agentic import tools
from cancer_agentic.tools import (
    available_tool_schemas,
    compute_volumes,
    execute_tool,
    segment_organs,
)


def _case(tmp_path: Path) -> CancerCase:
    ct_path = tmp_path / "ct.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.int16), np.eye(4)), ct_path)
    return CancerCase(
        case_id="test",
        age=63,
        sex="F",
        phase="portal_venous",
        ct_path=ct_path,
        reference_report="hidden",
        icd10_code="C22.0",
    )


class WorkflowTests(unittest.TestCase):
    @unittest.skipUnless(SETTINGS.metadata_csv.is_file(), "needs the liver cohort data (CANCER_DATA_ROOT)")
    def test_dataset_has_all_local_cts(self) -> None:
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 1)
        self.assertEqual(len(cases), len({case.case_id for case in cases}))
        self.assertTrue(all(case.ct_path.is_file() for case in cases))

    def test_patient_discloses_only_age_and_sex(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            patient = PatientAgent(_case(Path(directory)))
            self.assertEqual(
                patient.answer("What are your age and sex?"),
                "I am 63 years old. My sex is female.",
            )
            self.assertEqual(
                patient.answer("What did your CT show?"),
                "I can only provide my age and sex.",
            )

    def test_report_can_be_submitted_at_any_time_and_then_ends_the_encounter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(_case(Path(directory)))
            submitted = execute_tool(ctx, "submit_report", {"report": "Final report"})
            self.assertEqual(submitted["status"], "submitted")
            after_report = execute_tool(
                ctx, "ask_patient", {"question": "Age?"}
            )
            self.assertEqual(after_report["status"], "blocked")
            self.assertIn("last action", physician_system_prompt("liver"))
            self.assertIn("Aggregate all of the information", physician_system_prompt("liver"))

    def test_separate_segmentation_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            segments = np.zeros((10, 10, 10), dtype=np.uint8)
            segments[0:2, 0:2, 0:2] = 1
            segments[2:4, 0:2, 0:2] = 8
            organs = np.zeros((10, 10, 10), dtype=np.uint8)
            organs[0:2, 0:2, 2:4] = 2
            organs[0:2, 2:4, 2:4] = 3
            organs[0:2, 2:4, 0:2] = 5
            organs[0:2, 4:6, 0:2] = 6
            organs[0:2, 6:8, 2:4] = 7
            organs[0:2, 6:8, 0:2] = 64
            vessels = np.zeros((10, 10, 10), dtype=np.uint8)
            vessels[0:2, 8:10, 0:2] = 1
            segments_path = root / "liver_segments.nii.gz"
            organs_path = root / "organs_total.nii.gz"
            vessels_path = root / "liver_vessels.nii.gz"
            nib.save(nib.Nifti1Image(segments, np.eye(4)), segments_path)
            nib.save(nib.Nifti1Image(organs, np.eye(4)), organs_path)
            nib.save(nib.Nifti1Image(vessels, np.eye(4)), vessels_path)
            liver = summarize_liver_segments(segments_path)
            selected = summarize_selected_organs(organs_path, vessels_path)
            # These test masks sit on the first slice, which is the scan edge.
            self.assertEqual(liver["scan_coverage"]["liver_touches_scan_edge"], ["inferior"])
            self.assertTrue(liver["scan_coverage"]["liver_volume_is_lower_bound"])
            self.assertIn("lower bound", liver["scan_coverage"]["coverage_note"])
            self.assertEqual(selected["scan_coverage"]["liver_touches_scan_edge"], ["inferior"])
            self.assertEqual(liver["liver_volume_ml"], 0.02)
            self.assertEqual(selected["liver_volume_ml"], 0.01)
            self.assertEqual(selected["kidney_volume_ml"], 0.02)
            self.assertEqual(selected["pancreas_volume_ml"], 0.01)
            self.assertEqual(selected["stomach_volume_ml"], 0.01)
            self.assertEqual(selected["portal_vein_and_splenic_vein_volume_ml"], 0.01)
            self.assertEqual(selected["liver_vessels_volume_ml"], 0.01)
            self.assertEqual(set(selected["structure_volumes_ml"]), {
                "kidney_right",
                "kidney_left",
                "liver",
                "stomach",
                "pancreas",
                "portal_vein_and_splenic_vein",
                "liver_vessels",
            })

    def test_compute_volumes_requires_both_masks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ctx = EncounterContext(_case(root))
            early = compute_volumes(ctx)
            self.assertEqual(early["status"], "needs_input")
            self.assertIn("Liver segment segmentation is needed.", early["message"])
            self.assertIn("Lesion segmentation is needed.", early["message"])
            self.assertIn(
                "compute_volumes",
                {schema["function"]["name"] for schema in available_tool_schemas(ctx)},
            )
            mask_dir = root / "segmentations" / "test"
            mask_dir.mkdir(parents=True)
            segments = np.zeros((10, 10, 10), dtype=np.uint8)
            segments[0:2, 0:2, 0:2] = 1
            lesions = np.zeros((10, 10, 10), dtype=np.uint8)
            lesions[4:8, 4:8, 4:8] = 1
            nib.save(nib.Nifti1Image(segments, np.eye(4)), mask_dir / "liver_segments.nii.gz")
            nib.save(nib.Nifti1Image(lesions, np.eye(4)), mask_dir / "liver_lesions.nii.gz")
            ctx.state.liver_segments_segmented = True
            ctx.state.liver_lesions_segmented = True
            with patch.object(tools, "SETTINGS", replace(SETTINGS, output_dir=root)):
                result = compute_volumes(ctx)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["liver_volume_ml"], 0.01)
            self.assertEqual(result["lesion_count"], 1)
            self.assertEqual(result["total_lesion_volume_ml"], 0.064)
            self.assertIn("liver_segment_1", result["couinaud_segment_volumes_ml"])
            self.assertEqual(result["lesion_fraction_of_liver_percent"], 640.0)
            self.assertTrue(result["liver_scan_coverage"]["liver_volume_is_lower_bound"])
            self.assertEqual(result["lesions_not_listed"], 0)
            self.assertIn("26-connected", result["counting_rule"])

    def test_lesion_location_uses_saved_organ_and_segment_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            organs = np.zeros((8, 8, 8), dtype=np.uint8)
            organs[:, :, :] = 5
            organs[0:2, 0:2, 0:2] = 7
            segments = np.zeros((8, 8, 8), dtype=np.uint8)
            segments[:, :, :] = 2
            segments[0:2, 0:2, 0:2] = 4
            lesion = np.zeros((8, 8, 8), dtype=np.uint8)
            lesion[1:4, 1:4, 1:4] = 1
            organ_path = root / "organs.nii.gz"
            segment_path = root / "segments.nii.gz"
            lesion_path = root / "lesion.nii.gz"
            affine = np.eye(4)
            nib.save(nib.Nifti1Image(organs, affine), organ_path)
            nib.save(nib.Nifti1Image(segments, affine), segment_path)
            nib.save(nib.Nifti1Image(lesion, affine), lesion_path)
            organ_hit = locate_overlap(lesion_path, organ_path, TOTAL_ORGAN_LABELS)
            segment_hit = locate_overlap(lesion_path, segment_path, LIVER_SEGMENT_LABELS)
            self.assertEqual(organ_hit["primary_location"], "liver")
            self.assertEqual(segment_hit["primary_location"], "liver_segment_2")
            self.assertTrue(any(item["name"] == "pancreas" for item in organ_hit["locations"]))
            self.assertTrue(any(item["name"] == "liver_segment_4" for item in segment_hit["locations"]))

    def test_location_tools_ask_for_the_missing_segmentation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(_case(Path(directory)))
            organ = execute_tool(ctx, "locate_tumor_organ")
            segment = execute_tool(ctx, "locate_liver_lesion_segment")
            self.assertEqual(organ["status"], "needs_input")
            self.assertIn("Organ segmentation is needed.", organ["message"])
            self.assertIn("Lesion segmentation is needed.", organ["message"])
            self.assertEqual(segment["status"], "needs_input")
            self.assertIn("Liver segment segmentation is needed.", segment["message"])
            self.assertIn("Lesion segmentation is needed.", segment["message"])
            offered = {schema["function"]["name"] for schema in available_tool_schemas(ctx)}
            self.assertIn("locate_tumor_organ", offered)
            self.assertIn("locate_liver_lesion_segment", offered)

    def test_staging_information_is_text_and_not_a_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            organs = np.zeros((8, 8, 8), dtype=np.uint8)
            organs[2:4, 2:4, 2:4] = 6
            organs[6:8, 6:8, 6:8] = 64
            vessels = np.zeros((8, 8, 8), dtype=np.uint8)
            vessels[4:6, 4:6, 4:6] = 1
            lesion = np.zeros((8, 8, 8), dtype=np.uint8)
            lesion[2:6, 2:6, 2:6] = 1
            organ_path = root / "organs_total.nii.gz"
            vessel_path = root / "liver_vessels.nii.gz"
            lesion_path = root / "liver_lesions.nii.gz"
            affine = np.eye(4)
            nib.save(nib.Nifti1Image(organs, affine), organ_path)
            nib.save(nib.Nifti1Image(vessels, affine), vessel_path)
            nib.save(nib.Nifti1Image(lesion, affine), lesion_path)
            result = describe_radiologic_staging(lesion_path, organ_path, vessel_path)
            self.assertEqual(result["lesion_count"], 1)
            self.assertEqual(result["total_lesion_volume_ml"], 0.064)
            self.assertTrue(result["overlaps_stomach"])
            self.assertTrue(result["overlaps_liver_vessels"])
            self.assertFalse(result["overlaps_portal_vein_and_splenic_vein"])
            self.assertTrue(result["overlaps_vessels"])
            text = result["information"]
            self.assertIn("not a cancer stage", text)
            self.assertIn("pathology", text)
            self.assertIn("Lesion count is 1.", text)
            self.assertIn("Total lesion volume is 0.064 mL.", text)
            self.assertIn("The lesion overlaps the stomach: 0.008 mL, 12.5% of the lesion.", text)
            self.assertIn("The lesion overlaps the liver vessels: 0.008 mL, 12.5% of the lesion.", text)
            self.assertIn(
                "The lesion does not overlap the portal vein and splenic vein; "
                "the closest distance is 1.7 mm.",
                text,
            )
            self.assertIn("does not by itself show invasion", text)
            self.assertNotIn("TNM", text)
            relations = result["structure_relations"]
            self.assertEqual(relations["stomach"]["overlap_volume_ml"], 0.008)
            self.assertEqual(relations["portal_vein_and_splenic_vein"]["min_distance_mm"], 1.7)

            ctx = EncounterContext(_case(root))
            early = execute_tool(ctx, "provide_staging_information")
            self.assertEqual(early["status"], "needs_input")
            self.assertIn("Organ segmentation is needed.", early["message"])
            self.assertIn("Lesion segmentation is needed.", early["message"])
            offered = {schema["function"]["name"] for schema in available_tool_schemas(ctx)}
            self.assertIn("provide_staging_information", offered)

            mask_dir = root / "segmentations" / "test"
            mask_dir.mkdir(parents=True)
            for path in (organ_path, vessel_path, lesion_path):
                path.replace(mask_dir / path.name)
            ctx.state.organs_segmented = True
            ctx.state.liver_lesions_segmented = True
            with patch.object(tools, "SETTINGS", replace(SETTINGS, output_dir=root)):
                staged = execute_tool(ctx, "provide_staging_information")
            self.assertEqual(staged["status"], "ok")
            self.assertIn("not a cancer stage", staged["information"])

    def test_abdominal_reasoning_tool_keeps_abdomen_and_can_be_retried(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(_case(Path(directory)))
            early = execute_tool(ctx, "reason_abdominal_ct")
            self.assertEqual(early["status"], "needs_input")
            self.assertEqual(early["message"], "CT reading is needed.")
            schemas = available_tool_schemas(ctx)
            offered = {schema["function"]["name"] for schema in schemas}
            self.assertIn("reason_abdominal_ct", offered)
            schema = next(
                item
                for item in schemas
                if item["function"]["name"] == "reason_abdominal_ct"
            )
            self.assertEqual(schema["function"]["parameters"]["properties"], {})

            execute_tool(ctx, "read_ct_scan")
            saved = {
                "status": "ok",
                "model": "nvidia/NV-Reason-CT",
                "anatomy_region": "abdomen",
                "prompt": "Provide a full reasoning analysis of this abdominal CT.",
                "report": "Abdominal reasoning.",
            }
            with patch("cancer_agentic.tools.run_nv_reason", return_value=saved) as runner:
                result = execute_tool(ctx, "reason_abdominal_ct")
            runner.assert_called_once()
            self.assertEqual(result["anatomy_region"], "abdomen")
            self.assertEqual(result["report"], "Abdominal reasoning.")
            self.assertTrue(ctx.state.ct_reasoning_completed)

    def test_binary_reference_tumor_measurement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mask = np.zeros((20, 20, 20), dtype=np.uint8)
            mask[2:6, 2:6, 2:6] = 1
            mask[10:15, 10:15, 10:15] = 1
            path = Path(directory) / "liver_lesion.nii.gz"
            nib.save(nib.Nifti1Image(mask, np.eye(4)), path)

            summary = summarize_liver_tumors(path)
            self.assertEqual(summary["lesion_count"], 2)
            self.assertEqual(summary["total_lesion_volume_ml"], 0.189)

    def test_lesion_counting_merges_touching_fragments_and_ignores_specks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mask = np.zeros((20, 20, 20), dtype=np.uint8)
            mask[2:6, 2:6, 2:6] = 1
            # Touches the first block only at a corner: one lesion when
            # diagonal neighbours are connected.
            mask[6:10, 6:10, 6:10] = 1
            mask[15, 15, 15] = 1
            path = Path(directory) / "liver_lesion.nii.gz"
            nib.save(nib.Nifti1Image(mask, np.eye(4)), path)
            summary = summarize_liver_tumors(path)
            self.assertEqual(summary["lesion_count"], 1)
            self.assertEqual(summary["total_lesion_volume_ml"], 0.128)
            self.assertEqual(summary["ignored_small_fragments"], 1)
            self.assertEqual(summary["ignored_small_fragment_volume_ml"], 0.001)

    def test_lesion_list_is_capped_but_counts_everything(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            mask = np.zeros((60, 10, 10), dtype=np.uint8)
            for index in range(7):
                start = index * 8
                mask[start : start + 4, 0:4, 0:4] = 1
            path = Path(directory) / "liver_lesion.nii.gz"
            nib.save(nib.Nifti1Image(mask, np.eye(4)), path)
            summary = summarize_liver_tumors(path)
            self.assertEqual(summary["lesion_count"], 7)
            self.assertEqual(len(summary["lesions"]), 5)
            self.assertEqual(summary["lesions_not_listed"], 2)
            self.assertEqual(summary["volume_not_listed_ml"], 0.128)
            self.assertEqual(summary["total_lesion_volume_ml"], 0.448)

    def test_lesion_mask_accepts_known_labels_and_rejects_unknown_ones(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = np.zeros((10, 10, 10), dtype=np.uint8)
            binary[0:4, 0:4, 0:4] = 1
            nnunet = np.zeros((10, 10, 10), dtype=np.uint8)
            nnunet[0:4, 0:4, 0:4] = 23
            nnunet[6:10, 6:10, 6:10] = 3  # another organ's lesion is ignored
            empty = np.zeros((10, 10, 10), dtype=np.uint8)
            unknown = np.zeros((10, 10, 10), dtype=np.uint8)
            unknown[0:4, 0:4, 0:4] = 1
            unknown[6:10, 6:10, 6:10] = 2
            paths = {}
            for name, data in (
                ("binary", binary),
                ("nnunet", nnunet),
                ("empty", empty),
                ("unknown", unknown),
            ):
                paths[name] = root / f"{name}.nii.gz"
                nib.save(nib.Nifti1Image(data, np.eye(4)), paths[name])
            self.assertEqual(summarize_liver_tumors(paths["binary"])["lesion_count"], 1)
            self.assertEqual(summarize_liver_tumors(paths["nnunet"])["lesion_count"], 1)
            self.assertEqual(summarize_liver_tumors(paths["empty"])["lesion_count"], 0)
            with self.assertRaises(ValueError):
                summarize_liver_tumors(paths["unknown"])

    def test_staging_reports_far_and_missing_structures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shape = (100, 10, 10)
            lesion = np.zeros(shape, dtype=np.uint8)
            lesion[2:6, 2:6, 2:6] = 1
            organs = np.zeros(shape, dtype=np.uint8)
            organs[90:94, 2:6, 2:6] = 64
            vessels = np.zeros(shape, dtype=np.uint8)
            paths = {}
            for name, data in (("lesion", lesion), ("organs", organs), ("vessels", vessels)):
                paths[name] = root / f"{name}.nii.gz"
                nib.save(nib.Nifti1Image(data, np.eye(4)), paths[name])
            result = describe_radiologic_staging(
                paths["lesion"], paths["organs"], paths["vessels"]
            )
            text = result["information"]
            self.assertFalse(result["overlaps_vessels"])
            self.assertIn("The segmentation did not find the stomach", text)
            self.assertIn("The segmentation did not find the liver vessels", text)
            self.assertIn(
                "does not overlap the portal vein and splenic vein and is more than 30 mm from it",
                text,
            )
            self.assertIsNone(
                result["structure_relations"]["portal_vein_and_splenic_vein"]["min_distance_mm"]
            )

    def test_short_scan_gets_a_coverage_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(_case(Path(directory)))
            result = execute_tool(ctx, "read_ct_scan")
            self.assertEqual(result["craniocaudal_coverage_mm"], 8.0)
            self.assertIn("underestimates", result["coverage_warning"])

    def test_scan_edge_uses_the_head_to_foot_axis_of_the_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # LAI orientation: array index 0 along the third axis is the head end.
            affine = np.diag([-1.0, 1.0, -1.0, 1.0])
            segments = np.zeros((10, 10, 10), dtype=np.uint8)
            segments[2:4, 2:4, 0:2] = 1
            top = root / "top.nii.gz"
            nib.save(nib.Nifti1Image(segments, affine), top)
            self.assertEqual(
                summarize_liver_segments(top)["scan_coverage"]["liver_touches_scan_edge"],
                ["superior"],
            )
            segments[:] = 0
            segments[2:4, 2:4, 3:6] = 1
            inside = root / "inside.nii.gz"
            nib.save(nib.Nifti1Image(segments, affine), inside)
            coverage = summarize_liver_segments(inside)["scan_coverage"]
            self.assertEqual(coverage["liver_touches_scan_edge"], [])
            self.assertFalse(coverage["liver_volume_is_lower_bound"])
            self.assertNotIn("coverage_note", coverage)

    def test_failed_segmentation_is_not_marked_done_and_can_be_retried(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ctx = EncounterContext(_case(root))
            early = execute_tool(ctx, "segment_liver_segments")
            self.assertEqual(early["status"], "needs_input")
            self.assertEqual(early["message"], "CT reading is needed.")
            execute_tool(ctx, "read_ct_scan")

            def offered() -> set[str]:
                return {s["function"]["name"] for s in available_tool_schemas(ctx)}

            with patch.object(
                tools, "run_totalsegmentator", side_effect=RuntimeError("boom")
            ):
                first = execute_tool(ctx, "segment_liver_segments")
                self.assertEqual(first["status"], "error")
                self.assertFalse(ctx.state.liver_segments_segmented)
                self.assertIn("segment_liver_segments", offered())
                execute_tool(ctx, "segment_liver_segments")
            # Two failures use the tool up, so the agent is not offered it forever.
            self.assertNotIn("segment_liver_segments", offered())

            segments = np.zeros((10, 10, 10), dtype=np.uint8)
            segments[2:4, 2:4, 2:4] = 1
            good = root / "liver_segments.nii.gz"
            nib.save(nib.Nifti1Image(segments, np.eye(4)), good)
            fresh = EncounterContext(_case(root))
            execute_tool(fresh, "read_ct_scan")
            with patch.object(tools, "run_totalsegmentator", return_value=good):
                ok = execute_tool(fresh, "segment_liver_segments")
            self.assertEqual(ok["status"], "ok")
            self.assertTrue(fresh.state.liver_segments_segmented)

    def test_organ_segmentation_is_done_only_when_every_part_worked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(_case(Path(directory)))
            execute_tool(ctx, "read_ct_scan")
            with patch.object(
                tools,
                "run_totalsegmentator",
                side_effect=[Path(directory) / "total.nii.gz", RuntimeError("vessels failed")],
            ):
                result = execute_tool(ctx, "segment_organs")
            self.assertEqual(result["status"], "error")
            self.assertFalse(ctx.state.organs_segmented)

    def test_tool_log_records_timing_and_order_problems(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(_case(Path(directory)))
            execute_tool(ctx, "locate_tumor_organ")
            execute_tool(ctx, "read_ct_scan")
            execute_tool(ctx, "ask_patient", {"question": "Age?"})
            for entry in ctx.state.tool_log:
                self.assertGreaterEqual(entry["duration_seconds"], 0.0)
                self.assertGreaterEqual(entry["seconds_since_start"], 0.0)
            summary = tool_use_summary(ctx)
            self.assertEqual(
                summary["tool_sequence"],
                ["locate_tumor_organ", "read_ct_scan", "ask_patient"],
            )
            self.assertEqual(summary["premature_calls"], 1)
            self.assertEqual(summary["failed_calls"], 0)
            self.assertIn("segment_organs", summary["tools_never_succeeded"])
            self.assertIn("locate_tumor_organ", summary["tools_never_succeeded"])
            self.assertNotIn("read_ct_scan", summary["tools_never_succeeded"])
            self.assertNotIn("submit_report", summary["tools_never_succeeded"])
            self.assertIn("read_ct_scan", summary["tool_seconds"])
            self.assertGreaterEqual(summary["encounter_seconds"], 0.0)

    def test_timed_out_tool_call_is_logged_before_the_case_ends(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ctx = EncounterContext(_case(Path(directory)), case_timeout_seconds=15 * 60)
            execute_tool(ctx, "read_ct_scan")
            ctx.started_at = time.monotonic() - 1000
            with self.assertRaises(SegmentationTimeout):
                execute_tool(ctx, "segment_organs")
            last = ctx.state.tool_log[-1]
            self.assertEqual(last["tool"], "segment_organs")
            self.assertEqual(last["result"]["status"], "timeout")
            self.assertEqual(tool_use_summary(ctx)["failed_calls"], 1)


    def test_case_timeout_stops_segmentation_and_can_be_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            context = EncounterContext(
                _case(Path(directory)),
                case_timeout_seconds=15 * 60,
            )
            context.started_at = time.monotonic() - 1000
            context.state.ct_read = True
            with self.assertRaises(SegmentationTimeout):
                segment_organs(context)
            with self.assertRaises(SegmentationTimeout):
                run_command(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    cwd=Path(directory),
                    timeout_seconds=1,
                )

class ExcludedCasesTests(unittest.TestCase):
    @unittest.skipUnless(SETTINGS.metadata_csv.is_file(), "needs the liver cohort data (CANCER_DATA_ROOT)")
    def test_excluded_file_removes_cases_from_cohort(self):
        from cancer_agentic.dataset import case_index, excluded_case_ids, load_cases

        excluded = excluded_case_ids()
        self.assertEqual(excluded, {"CV_00000863", "CV_00000973"})
        kept = {case.case_id for case in load_cases()}
        self.assertTrue(excluded.isdisjoint(kept))
        self.assertTrue(excluded <= set(case_index()))


if __name__ == "__main__":
    unittest.main()
