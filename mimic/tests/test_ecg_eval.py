"""Unit tests for ECG machine-report eval (taxonomy + secondary cardiac group)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from encounter_core.eval.ecg_eval import (
    build_ecg_diagnosis_ground_truth,
    clean_ecg_machine_report,
    extract_ecg_findings,
    match_ecg_machine_report,
    predict_cardiac_group,
)
from encounter_core.media_paths import DATASET_PACK
from encounter_core.eval.finding_match import (
    build_diagnosis_ground_truth,
    match_diagnosis_submission_rules,
    score_diagnosis_gt,
)

# Real ECG case bundles; the tests that need them are skipped when the file is missing.
ECG_BUNDLES = DATASET_PACK / "cases" / "ecg" / "ecg_case_bundles_initial_subset.jsonl"


class TestEcgClean(unittest.TestCase):
    def test_strips_boilerplate_and_soft_flags(self) -> None:
        raw = (
            "Age not entered, assumed to be 50 years old for purpose of ECG interpretation | "
            "Atrial fibrillation | Abnormal ECG | "
            "*** report made without knowing patient's sex or age *** | "
            "Left axis deviation"
        )
        cleaned = clean_ecg_machine_report(raw)
        self.assertIn("Atrial fibrillation", cleaned)
        self.assertIn("Left axis deviation", cleaned)
        self.assertNotIn("Age not entered", cleaned)
        self.assertNotIn("Abnormal ECG", cleaned)
        self.assertNotIn("report made without", cleaned.lower())

    def test_keeps_stemi_alert(self) -> None:
        cleaned = clean_ecg_machine_report(
            "*** CONSIDER ACUTE ST ELEVATION MI *** | Sinus rhythm"
        )
        self.assertIn("CONSIDER ACUTE ST ELEVATION MI", cleaned.upper())
        self.assertIn("Sinus rhythm", cleaned)


class TestEcgTaxonomy(unittest.TestCase):
    def test_afib_and_rbbb(self) -> None:
        text = "Atrial fibrillation | Incomplete RBBB | Right ventricular hypertrophy"
        findings = extract_ecg_findings(text)
        self.assertIn("atrial_fibrillation", findings)
        self.assertIn("incomplete_rbbb", findings)
        self.assertNotIn("rbbb", findings)  # incomplete supersedes
        self.assertIn("rvh", findings)

    def test_paced_rhythm(self) -> None:
        findings = extract_ecg_findings(
            "Ventricular pacing | Pacemaker rhythm - no further analysis | Abnormal ECG"
        )
        self.assertIn("ventricular_pacing", findings)

    def test_normal_match(self) -> None:
        m = match_ecg_machine_report("Normal sinus rhythm, normal ECG", "Sinus rhythm | Normal ECG")
        self.assertTrue(m["diagnosis_match"])

    def test_partial_clinical_overlap(self) -> None:
        gt = "Atrial fibrillation | Left axis deviation | Inferior infarct - age undetermined"
        pred = "Atrial fibrillation with possible inferior infarct"
        m = match_ecg_machine_report(pred, gt)
        self.assertTrue(m["diagnosis_match"])
        self.assertIn("atrial_fibrillation", m["finding_overlap"])

    def test_mismatch(self) -> None:
        m = match_ecg_machine_report(
            "Normal ECG, sinus rhythm",
            "Atrial flutter | Left axis deviation | Possible septal infarct",
        )
        self.assertFalse(m["diagnosis_match"])


class TestCardiacGroupSecondary(unittest.TestCase):
    def test_predict_mi(self) -> None:
        pred = predict_cardiac_group(
            "Likely NSTEMI with ischemic changes",
            {"myocardial_infarction", "heart_failure", "hypertension"},
        )
        self.assertEqual(pred, "myocardial_infarction")

    def test_predict_af(self) -> None:
        pred = predict_cardiac_group(
            "new atrial fibrillation with RVR",
            {"atrial_fibrillation_flutter", "conduction_arrhythmia"},
        )
        self.assertEqual(pred, "atrial_fibrillation_flutter")


class TestWiring(unittest.TestCase):
    def test_build_gt_from_bundle(self) -> None:
        if not ECG_BUNDLES.exists():
            self.skipTest("ECG bundles not on disk")
        row = json.loads(ECG_BUNDLES.read_text().splitlines()[0])
        gt = build_diagnosis_ground_truth(row)
        self.assertEqual(gt["modality"], "ecg")
        self.assertEqual(gt["question_type"], "ecg_machine_report")
        self.assertEqual(gt["eval_target"], "ecg_machine_report")
        self.assertTrue(gt["report_sentence"])
        self.assertNotIn("Abnormal ECG", gt["report_sentence"])

        # The ECG rule matcher is switched off (GREEN is the ECG report metric).
        m = match_diagnosis_submission_rules(gt["report_sentence"], gt)
        self.assertIsNone(m["diagnosis_match"])

    def test_score_diagnosis_logs_cardiac_group(self) -> None:
        if not ECG_BUNDLES.exists():
            self.skipTest("ECG bundles not on disk")
        backends = {}
        records = []
        for line in ECG_BUNDLES.read_text().splitlines()[:5]:
            row = json.loads(line)
            backends[row["case_id"]] = row
            gt = build_ecg_diagnosis_ground_truth(row)
            records.append(
                {
                    "case_id": row["case_id"],
                    "submitted": True,
                    "modality": "ecg",
                    "expected_specialty": "cardiology",
                    "specialty": "cardiology",
                    "submission": {"answer": gt["report_sentence"], "finding": gt["report_sentence"]},
                }
            )
        scores = score_diagnosis_gt(records, backends)
        self.assertEqual(scores["n_correct"], 0)   # rule matcher off for ECG
        self.assertIsNotNone(scores["cardiac_group"]["accuracy"])
        self.assertIsNotNone(scores["cardiac_group"]["macro_f1"])
        self.assertIsNotNone(scores["cardiac_group"]["weighted_f1"])


if __name__ == "__main__":
    unittest.main()
