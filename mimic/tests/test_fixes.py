"""Tests for the Responses-API instructions fix and the retry / fatal-error handling."""

from __future__ import annotations

import os
import io
import json
import unittest
import urllib.error
from unittest import mock
from unittest.mock import patch

from encounter_core.runner import llm_client
from encounter_core.runner.llm_client import ChatClient, FatalAPIError, is_fatal_api_error


def _http_error(code: int, body: str = "{}") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(body.encode()))


class _Resp:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self) -> bytes:
        return self._payload



class RetryTest(unittest.TestCase):
    def _post(self, side_effect):
        client = ChatClient(model="m", api_key="k")
        with patch("urllib.request.urlopen", side_effect=side_effect) as opened, \
                patch.object(llm_client.time, "sleep") as slept:
            try:
                result = client._post_json("https://x/v1/chat/completions", {})
            except Exception as exc:  # noqa: BLE001
                result = exc
        return result, opened, slept

    def test_rate_limit_and_overload_are_retried(self) -> None:
        result, opened, slept = self._post([_http_error(429), _http_error(529), _Resp({"ok": 1})])
        self.assertEqual(result, {"ok": 1})
        self.assertEqual(opened.call_count, 3)
        self.assertEqual(slept.call_count, 2)

    def test_exhausted_credit_is_fatal_and_not_retried(self) -> None:
        body = '{"error":{"message":"Your credit balance is too low to access the API."}}'
        result, opened, slept = self._post([_http_error(400, body)])
        self.assertIsInstance(result, FatalAPIError)
        self.assertEqual(opened.call_count, 1)
        slept.assert_not_called()

    def test_bad_request_is_neither_retried_nor_fatal(self) -> None:
        result, opened, _ = self._post([_http_error(400, '{"error":{"message":"bad schema"}}')])
        self.assertIsInstance(result, RuntimeError)
        self.assertNotIsInstance(result, FatalAPIError)
        self.assertEqual(opened.call_count, 1)

    def test_classifier(self) -> None:
        self.assertTrue(is_fatal_api_error(RuntimeError("Your credit balance is too low")))
        self.assertFalse(is_fatal_api_error(RuntimeError("Chat API timed out")))


class FatalRecordTest(unittest.TestCase):
    def test_credit_error_in_a_case_record_is_fatal(self) -> None:
        from encounter_core.runner.run_encounter import is_fatal_record

        credit = {"error": 'Chat API error 400: {"message":"Your credit balance is too low"}'}
        self.assertTrue(is_fatal_record(credit))
        self.assertFalse(is_fatal_record({"error": "Chat API timed out after 600s"}))
        self.assertFalse(is_fatal_record({"error": None, "submitted": True}))


class EchoFrameSettingsTest(unittest.TestCase):
    # A real echo clip from the case pack (the frame test is skipped without one).
    CLIP = os.environ.get("TEST_ECHO_CLIP", "")

    def _env(self, **values):
        import os
        keys = ("ECHO_FRAMES", "QWEN_ECHO_FRAMES", "OTHER_ECHO_FRAMES", "ECHO_FRAME_SIZE")
        cleaned = {k: v for k, v in os.environ.items() if k not in keys}
        cleaned.update(values)
        return patch.dict(os.environ, cleaned, clear=True)

    def test_frame_count_precedence_and_default(self) -> None:
        from encounter_core.runner.vlm_client import _echo_frame_count

        with self._env():
            self.assertEqual(_echo_frame_count("QWEN_ECHO_FRAMES"), 24)
        with self._env(QWEN_ECHO_FRAMES="12"):
            self.assertEqual(_echo_frame_count("QWEN_ECHO_FRAMES"), 12)
            self.assertEqual(_echo_frame_count("OTHER_ECHO_FRAMES"), 24)  # other backend's name ignored
        with self._env(QWEN_ECHO_FRAMES="12", ECHO_FRAMES="8"):
            self.assertEqual(_echo_frame_count("QWEN_ECHO_FRAMES"), 8)  # generic name wins
        with self._env(ECHO_FRAMES="lots"):
            with self.assertRaises(ValueError):
                _echo_frame_count()

    def test_frame_size_default_and_clamp(self) -> None:
        from encounter_core.runner.vlm_client import _echo_frame_size

        with self._env():
            self.assertEqual(_echo_frame_size(), 512)
        with self._env(ECHO_FRAME_SIZE="256"):
            self.assertEqual(_echo_frame_size(), 256)
        with self._env(ECHO_FRAME_SIZE="99999"):
            self.assertEqual(_echo_frame_size(), 2048)

    def test_size_change_gets_its_own_cache_and_new_resolution(self) -> None:
        import os
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        if not (shutil.which("ffmpeg") and shutil.which("ffprobe") and Path(self.CLIP).exists()):
            self.skipTest("ffmpeg or the sample echo clip is not available")
        from encounter_core.runner.vlm_client import _extract_echo_frames

        cache = tempfile.mkdtemp()

        def width(path: str) -> int:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width", "-of", "csv=p=0", path],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            return int(out)

        with self._env(ECHO_VLM_CACHE=cache, ECHO_FRAME_SIZE="512", PATH=os.environ["PATH"]):
            big = _extract_echo_frames(self.CLIP, 6)
        with self._env(ECHO_VLM_CACHE=cache, ECHO_FRAME_SIZE="256", PATH=os.environ["PATH"]):
            small = _extract_echo_frames(self.CLIP, 6)
        self.assertEqual(len(big), 6)
        self.assertNotEqual(Path(big[0]).parent, Path(small[0]).parent)
        self.assertLessEqual(width(small[0]), 256)
        self.assertGreater(width(big[0]), 256)


class GreenScoreTests(unittest.TestCase):
    def test_all_missed_scores_zero_not_none(self):
        from encounter_core.eval.green_echo import compute_green_score
        self.assertEqual(compute_green_score(0, 0, 3), 0.0)

    def test_no_reference_is_none(self):
        from encounter_core.eval.green_echo import compute_green_score
        self.assertIsNone(compute_green_score(0, 0, 0))
        self.assertIsNone(compute_green_score(0, 0))

    def test_normal_cases_unchanged(self):
        from encounter_core.eval.green_echo import compute_green_score
        self.assertEqual(compute_green_score(0, 2, 3), 0.0)
        self.assertEqual(compute_green_score(2, 2, 4), 0.5)


class IncrementalOutputTests(unittest.TestCase):
    def test_append_keeps_cases_and_finalize_replaces_header(self):
        import json, tempfile
        from pathlib import Path
        from encounter_core.runner.run_encounter import _append_record, _finalize_output
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "run.jsonl"
            p.write_text(json.dumps({"run_config": {"status": "running"}}) + "\n")
            _append_record(p, {"case_id": "a"})
            _append_record(p, {"case_id": "b"})
            # simulated crash here: both cases must already be on disk
            rows = [json.loads(l) for l in p.read_text().splitlines()]
            self.assertEqual(rows[0]["run_config"]["status"], "running")
            self.assertEqual([r["case_id"] for r in rows[1:]], ["a", "b"])
            _finalize_output(p, {"status": "complete", "n_cases_run": 2}, [{"case_id": "a"}, {"case_id": "b"}])
            rows = [json.loads(l) for l in p.read_text().splitlines()]
            self.assertEqual(rows[0]["run_config"]["status"], "complete")
            self.assertEqual(len(rows), 3)
            self.assertFalse(p.with_name("run.jsonl.tmp").exists())



class EchoStructureHintTests(unittest.TestCase):
    def _ctx(self, hint):
        from encounter_core.tools.context import ToolContext
        backend = {"case_id": "c", "echo_encounter": {"video_path": "", "view": "A4C",
                   "structure": "Mitral Valve", "question_type": "yes_no"}}
        seen = {}
        def vlm(path, meta):
            from encounter_core.runner.vlm_client import _echo_prompt
            seen["meta"] = meta
            seen["prompt"] = _echo_prompt(meta)
            return "ok"
        ctx = ToolContext(backend=backend, encounter={}, vlm_responder=vlm)
        ctx.echo_structure_hint = hint
        ctx.state.echo_ordered = True
        return ctx, seen

    def test_include_passes_structure(self):
        from encounter_core.tools.imaging.echo import read_echo
        ctx, seen = self._ctx(True)
        read_echo(ctx)
        self.assertEqual(seen["meta"]["structure"], "Mitral Valve")
        self.assertIn("Focus structure: Mitral Valve", seen["prompt"])

    def test_exclude_withholds_structure(self):
        from encounter_core.tools.imaging.echo import read_echo
        ctx, seen = self._ctx(False)
        read_echo(ctx)
        self.assertIsNone(seen["meta"]["structure"])
        self.assertIsNone(seen["meta"]["question_type"])
        self.assertNotIn("Mitral", seen["prompt"])
        self.assertNotIn("Focus structure", seen["prompt"])


class QwenServerKeyTests(unittest.TestCase):
    def test_key_defaults_to_empty_marker(self):
        from unittest import mock
        from encounter_core.runner.model_presets import chat_client_options
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QWEN_API_KEY", None)
            self.assertEqual(chat_client_options("qwen3.8-server")["api_key"], "EMPTY")
        with mock.patch.dict(os.environ, {"QWEN_API_KEY": "real"}):
            self.assertEqual(chat_client_options("qwen3.8-server")["api_key"], "real")


class EchoQaLabelTests(unittest.TestCase):
    """Echo diagnosis_gt: EchoQA answer as GT, reader labels, within-one-step."""

    def _gt(self, qtype, answer, question="What is the severity of left ventricular hypertrophy?"):
        from encounter_core.eval.finding_match import build_diagnosis_ground_truth

        return build_diagnosis_ground_truth({
            "case_id": "x",
            "echo_encounter": {"structure": "Left Ventricle"},
            "hidden_eval": {"question": question, "question_type": qtype, "answer": answer},
            "oracle": {"echo_report": "There is severe left ventricular hypertrophy with a normal cavity size."},
        })

    def test_gt_is_echoqa_answer_not_report_rules(self):
        gt = self._gt("severity", "Severe")
        self.assertEqual(gt["expected_label"], "severe")
        self.assertEqual(gt["report_severity"], "normal")  # the old order-biased rule
        self.assertEqual(self._gt("severity", "Mild/Moderate")["expected_label"], "mild/moderate")
        self.assertEqual(self._gt("yes_no", "No", "Is there pericardial effusion?")["expected_label"], "no")
        self.assertIsNone(self._gt("numeric", "55%")["expected_label"])

    def test_within_one_step(self):
        from encounter_core.eval.finding_match import severity_within_one_step as w

        self.assertTrue(w("mild", "mild/moderate"))
        self.assertTrue(w("moderate/severe", "severe"))
        self.assertFalse(w("mild", "moderate"))
        self.assertFalse(w("normal", "mild"))
        self.assertFalse(w("not_answered", "mild"))

    def test_rule_reader_hedge_is_not_answered(self):
        from encounter_core.eval.finding_match import match_diagnosis_submission

        gt = self._gt("yes_no", "No", "Is there aortic valve stenosis?")
        hedge = "Aortic valve dysfunction cannot be reliably determined; leaflets poorly visualized."
        m = match_diagnosis_submission(hedge, gt)
        self.assertEqual(m["predicted_label"], "not_answered")
        self.assertFalse(m["diagnosis_match"])
        m = match_diagnosis_submission("No aortic stenosis; the aortic valve opens normally.", gt)
        self.assertTrue(m["diagnosis_match"])

    def test_rule_reader_compound_severity(self):
        from encounter_core.eval.finding_match import match_diagnosis_submission

        gt = self._gt("severity", "Mild/Moderate")
        m = match_diagnosis_submission("Mild-to-moderate concentric LVH with normal cavity size.", gt)
        self.assertEqual(m["predicted_label"], "mild/moderate")
        self.assertTrue(m["diagnosis_match"])


    def test_summary_metrics(self):
        from encounter_core.eval.finding_match import _echo_label_summary

        cases = [
            {"submitted": True, "expected_label": "no", "question_type": "yes_no",
             "diagnosis_match": True, "not_answered": False},
            {"submitted": True, "expected_label": "yes", "question_type": "yes_no",
             "diagnosis_match": False, "not_answered": True},
            {"submitted": True, "expected_label": "mild", "question_type": "severity",
             "diagnosis_match": False, "not_answered": False, "within_one_step": True},
        ]
        s = _echo_label_summary(cases)
        self.assertAlmostEqual(s["accuracy"], 1 / 3)
        self.assertAlmostEqual(s["not_answered_rate"], 1 / 3)
        self.assertAlmostEqual(s["yes_no"]["balanced_accuracy"], 0.5)
        self.assertEqual(s["yes_no"]["always_no_baseline"], 0.5)
        self.assertEqual(s["severity"]["within_one_step_accuracy"], 1.0)



class EchoQaFollowupTests(unittest.TestCase):
    """Post-diagnosis EchoQA question: context only, dataset order, no fallback guess."""

    def _ctx(self):
        from encounter_core.tools.context import ToolContext

        backend = {
            "case_id": "c1",
            "echo_encounter": {"structure": "Left Ventricle"},
            "hidden_eval": {
                "question": "What is the severity of left ventricular hypertrophy?",
                "question_type": "severity",
                "options": {"A": "Severe", "B": "Normal", "C": "Mild", "D": "Moderate"},
                "correct_option": "C",
                "answer": "Mild",
            },
        }
        return ToolContext(backend=backend, encounter={})

    @staticmethod
    def _call(option, cid="t1"):
        return {"id": cid, "type": "function", "function": {
            "name": "answer_question",
            "arguments": json.dumps({"option": option, "rationale": "why"})}}

    def _client(self, *replies):
        fake = mock.Mock()
        fake.chat.side_effect = [
            mock.Mock(content=c, tool_calls=t) for c, t in replies
        ]
        return fake

    def test_answer_recorded_and_prompt_has_dataset_order_no_key(self):
        from encounter_core.runner.encounter_loop import run_followup_question

        fake = self._client((None, [self._call("c")]))
        rec = run_followup_question(self._ctx(), fake, [{"role": "user", "content": "hi"}])
        self.assertEqual(rec["status"], "answered")
        self.assertEqual(rec["option"], "C")
        self.assertEqual(rec["answer_text"], "Mild")
        prompt = rec["messages"][0]["content"]
        self.assertLess(prompt.index("A) Severe"), prompt.index("B) Normal"))
        self.assertLess(prompt.index("B) Normal"), prompt.index("C) Mild"))
        self.assertNotIn("correct", prompt.lower())
        sent_tools = fake.chat.call_args.kwargs["tools"]
        self.assertEqual([t["function"]["name"] for t in sent_tools], ["answer_question"])

    def test_retry_then_answer(self):
        from encounter_core.runner.encounter_loop import run_followup_question

        fake = self._client(("I think mild.", None), (None, [self._call("C")]))
        rec = run_followup_question(self._ctx(), fake, [])
        self.assertEqual(rec["option"], "C")
        self.assertEqual(rec["attempts"], 2)

    def test_no_valid_answer_is_none_not_first_option(self):
        from encounter_core.runner.encounter_loop import run_followup_question

        fake = self._client(("Mild.", None), (None, [self._call("Z")]))
        rec = run_followup_question(self._ctx(), fake, [])
        self.assertIsNone(rec["option"])
        self.assertEqual(rec["status"], "no_answer")

    def test_fatal_error_propagates(self):
        from encounter_core.runner.encounter_loop import run_followup_question

        fake = mock.Mock()
        fake.chat.side_effect = FatalAPIError("401 invalid key")
        with self.assertRaises(FatalAPIError):
            run_followup_question(self._ctx(), fake, [])

    def test_dangling_tool_calls_closed(self):
        from encounter_core.runner.encounter_loop import _close_dangling_tool_calls

        msgs = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "function": {"name": "submit_diagnosis"}},
                {"id": "b", "function": {"name": "ask_patient"}}]},
            {"role": "tool", "tool_call_id": "a", "name": "submit_diagnosis", "content": "ok"},
        ]
        _close_dangling_tool_calls(msgs)
        self.assertEqual(msgs[-1]["tool_call_id"], "b")

    def test_score_echoqa(self):
        from encounter_core.eval.finding_match import score_echoqa

        backend = {
            "s1": {"hidden_eval": {"question_type": "severity", "correct_option": "C", "answer": "Mild"}},
            "s2": {"hidden_eval": {"question_type": "severity", "correct_option": "A", "answer": "Moderate"}},
            "y1": {"hidden_eval": {"question_type": "yes_no", "correct_option": "B", "answer": "No"}},
            "y2": {"hidden_eval": {"question_type": "yes_no", "correct_option": "A", "answer": "Yes"}},
        }
        sev_opts = [["A", "Moderate"], ["B", "Normal"], ["C", "Mild"], ["D", "Mild/Moderate"]]
        yn_opts = [["A", "Yes"], ["B", "No"]]
        recs = [
            {"case_id": "s1", "echoqa": {"options": sev_opts, "option": "C", "status": "answered"}},
            {"case_id": "s2", "echoqa": {"options": sev_opts, "option": "D", "status": "answered"}},
            {"case_id": "y1", "echoqa": {"options": yn_opts, "option": "B", "status": "answered"}},
            {"case_id": "y2", "echoqa": {"options": yn_opts, "option": None, "status": "no_answer"}},
        ]
        out = score_echoqa(recs, backend)
        self.assertEqual(out["accuracy"], 0.5)
        self.assertEqual(out["no_answer_rate"], 0.25)
        self.assertEqual(out["severity"]["within_one_step_accuracy"], 1.0)
        self.assertEqual(out["yes_no"]["balanced_accuracy"], 0.5)
        self.assertIsNone(score_echoqa([{"case_id": "s1"}], backend))



class CxrEvalChangesTests(unittest.TestCase):
    """CXR: rule matcher switched off; GREEN prompt grades current state, no objective."""

    def test_cxr_rules_disabled_and_left_out_of_accuracy(self):
        from encounter_core.eval.finding_match import score_diagnosis_gt

        backend = {"c1": {
            "case_id": "c1", "cxr_encounter": {"dicom_abspaths": ["x.dcm"]},
            "hidden_eval": {"answer_primary_pulmonary_group": "pneumonia_influenza"},
            "oracle": {"impression": "Right middle lobe pneumonia."},
        }}
        recs = [{"case_id": "c1", "submitted": True,
                 "submission": {"finding": "No pneumonia, pleural effusion or pneumothorax."}}]
        out = score_diagnosis_gt(recs, backend)
        self.assertIsNone(out["per_case"][0]["diagnosis_match"])
        self.assertEqual(out["n_scored"], 0)
        self.assertIsNone(out["accuracy"])

    def _judge(self, modality, **kw):
        from encounter_core.eval import green_echo

        fake = mock.Mock()
        fake.chat.return_value = mock.Mock(content='{"reference_findings": [], "matched_findings": []}')
        ref = {"structure_excerpt": "Clear lungs.", "structure": "chest radiograph",
               "modality": modality, "physician_objective": "Evaluate pneumonia using history"}
        green_echo.green_echo_judge("Normal chest.", ref, client=fake, **kw)
        system, user = fake.chat.call_args.args[0]
        return system["content"], user["content"]

    def test_cxr_prompt_has_no_objective_and_current_state_rule(self):
        system, user = self._judge("cxr")
        self.assertNotIn("Physician objective", user)
        self.assertIn("CURRENT", system)

    def test_echo_prompt_unchanged_ecg_objective_dropped(self):
        from encounter_core.eval.green_echo import GREEN_ECG_SYSTEM

        _, user = self._judge("echo")
        self.assertIn("Physician objective", user)
        system, user = self._judge("ecg")
        self.assertNotIn("Physician objective", user)
        self.assertEqual(system, GREEN_ECG_SYSTEM)


class CxrDxFollowupTests(unittest.TestCase):
    """CXR follow-up: primary admission diagnosis over the 9 cohort groups."""

    def _ctx(self):
        from encounter_core.tools.context import ToolContext

        return ToolContext(backend={"case_id": "c1", "cxr_encounter": {"dicom_abspaths": ["x.dcm"]}},
                           encounter={})

    def test_spec_nine_fixed_options(self):
        from encounter_core.runner.encounter_loop import followup_spec

        spec = followup_spec(self._ctx())
        self.assertEqual(spec["kind"], "cxr_primary_dx")
        self.assertEqual(spec["question"], "What is the primary diagnosis for this admission?")
        self.assertEqual([k for k, _ in spec["options"]], list("ABCDEFGHI"))
        self.assertEqual(spec["options"][0], ("A", "Pneumonia or influenza"))

    def test_followup_record_field_and_prompt(self):
        from encounter_core.runner.encounter_loop import run_followup_question

        fake = mock.Mock()
        call = {"id": "t", "type": "function", "function": {
            "name": "answer_question", "arguments": json.dumps({"option": "B", "rationale": "r"})}}
        fake.chat.return_value = mock.Mock(content=None, tool_calls=[call])
        rec = run_followup_question(self._ctx(), fake, [])
        self.assertEqual(rec["kind"], "cxr_primary_dx")
        self.assertEqual(rec["answer_text"], "COPD (chronic obstructive pulmonary disease)")
        self.assertIn("question about the patient's case", rec["messages"][0]["content"])

    def test_score_strict_and_lenient(self):
        from encounter_core.eval.finding_match import score_cxr_dx

        backend = {
            "p": {"mimic_validation": {"primary_pulmonary_group": "pneumonia_influenza",
                                       "pulmonary_groups": "copd|pneumonia_influenza"}},
            "q": {"mimic_validation": {"primary_pulmonary_group": "asthma",
                                       "pulmonary_groups": "asthma"}},
        }
        recs = [
            {"case_id": "p", "followup": {"kind": "cxr_primary_dx", "option": "B", "status": "answered"}},
            {"case_id": "q", "followup": {"kind": "cxr_primary_dx", "option": None, "status": "no_answer"}},
        ]
        out = score_cxr_dx(recs, backend)
        self.assertEqual(out["strict_accuracy"], 0.0)
        self.assertEqual(out["lenient_accuracy"], 0.5)
        self.assertEqual(out["no_answer_rate"], 0.5)
        self.assertEqual(out["per_case"][0]["chosen_group"], "copd")


class EcgEvalChangesTests(unittest.TestCase):
    """ECG: rules off, GREEN prompt without the objective, readout cleaned, 12-group follow-up."""

    def _ctx(self):
        from encounter_core.tools.context import ToolContext

        ctx = ToolContext(backend={"case_id": "e", "ecg_encounter": {}}, encounter={})
        ctx.modality = "ecg"
        return ctx

    def test_spec_twelve_fixed_options(self):
        from encounter_core.runner.encounter_loop import followup_spec

        spec = followup_spec(self._ctx())
        self.assertEqual(spec["kind"], "ecg_primary_dx")
        self.assertEqual(spec["question"], "What is the primary diagnosis for this admission?")
        self.assertEqual([k for k, _ in spec["options"]], list("ABCDEFGHIJKL"))
        self.assertEqual(spec["options"][0], ("A", "Myocardial infarction"))

    def test_score_strict_and_lenient(self):
        from encounter_core.eval.finding_match import score_ecg_dx

        backend = {
            "p": {"hidden_eval": {"answer_primary_cardiac_group": "myocardial_infarction"},
                  "mimic_validation": {"cardiac_groups": "myocardial_infarction|heart_failure"}},
            "q": {"mimic_validation": {"primary_cardiac_group": "hypertension",
                                       "cardiac_groups": "hypertension"}},
        }
        recs = [
            {"case_id": "p", "followup": {"kind": "ecg_primary_dx", "option": "C", "status": "answered"}},
            {"case_id": "q", "followup": {"kind": "ecg_primary_dx", "option": "G", "status": "answered"}},
        ]
        out = score_ecg_dx(recs, backend)
        self.assertEqual(out["per_case"][0]["chosen_group"], "heart_failure")
        self.assertEqual(out["strict_accuracy"], 0.5)
        self.assertEqual(out["lenient_accuracy"], 1.0)
        self.assertEqual(out["no_answer_rate"], 0.0)

    def test_rule_matcher_disabled(self):
        from encounter_core.eval.finding_match import match_diagnosis_submission_rules

        gt = {"question_type": "ecg_machine_report", "report_sentence": "Sinus rhythm. RBBB.",
              "modality": "ecg"}
        out = match_diagnosis_submission_rules("Sinus rhythm with RBBB", gt)
        self.assertIsNone(out["diagnosis_match"])
        self.assertEqual(out["method"], "ecg_rules_disabled")

    def test_green_ecg_no_objective(self):
        from encounter_core.eval import green_echo

        fake = mock.Mock()
        fake.chat.return_value = mock.Mock(content='{"green_score": 1.0}', tool_calls=None)
        gt = {"modality": "ecg", "structure": "atrial_fibrillation_flutter",
              "structure_excerpt": "Sinus bradycardia.",
              "physician_objective": "Evaluate atrial fibrillation / flutter using history and ECG."}
        green_echo.green_echo_judge("sinus bradycardia", gt, client=fake)
        sent = fake.chat.call_args[0][0]
        self.assertNotIn("Physician objective", sent[1]["content"])
        self.assertIn("Weak statements are MINOR", sent[0]["content"])

    def test_readout_has_no_instruction_or_aligned_tags(self):
        from encounter_core.tools.imaging.ecg_hybrid import format_hybrid_markdown

        md = format_hybrid_markdown(
            {"heart_rate_bpm": 70.0},
            {"top": [{"label": "RIGHT BUNDLE BRANCH BLOCK", "probability": 0.98}]},
            waveform_stem="x",
        )
        self.assertIn("RIGHT BUNDLE BRANCH BLOCK", md)
        self.assertNotIn("aligned finding", md)
        self.assertNotIn("submit_diagnosis", md)


class LeakCutTests(unittest.TestCase):
    """The patient prompt reads history_narrative_presentation when a case has it."""

    def test_patient_prompt_prefers_cut_narrative(self):
        from encounter_core.runner.prompts import format_patient_system

        pp = {"history_narrative": "Dyspnea. CXR showed LLL opacities.",
              "history_narrative_presentation": "Dyspnea."}
        self.assertNotIn("LLL", format_patient_system(pp))
        self.assertIn("LLL", format_patient_system({"history_narrative": pp["history_narrative"]}))


class TokenAccountingTests(unittest.TestCase):
    """Per-role token accounting and provider quirks."""

    def test_hidden_thinking_tokens_counted_as_output(self):
        from encounter_core.runner.llm_client import usage_counts

        u = usage_counts({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 170})
        self.assertEqual(u["completion_tokens"], 70)
        self.assertEqual(u["reasoning_tokens"], 50)
        self.assertEqual(u["total_tokens"], 170)

    def test_openai_usage_unchanged(self):
        from encounter_core.runner.llm_client import usage_counts

        u = usage_counts({"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                          "completion_tokens_details": {"reasoning_tokens": 5}})
        self.assertEqual((u["completion_tokens"], u["reasoning_tokens"]), (20, 5))

    def test_usage_delta_and_sum(self):
        from encounter_core.runner.llm_client import sum_token_usage, usage_delta

        a = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "calls": 2}
        b = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5, "calls": 1}
        d = usage_delta(a, b)
        self.assertEqual((d["total_tokens"], d["calls"]), (10, 1))
        self.assertEqual(sum_token_usage([d, b, None])["total_tokens"], 15)

    def test_followup_records_its_tokens(self):
        from encounter_core.runner.encounter_loop import run_followup_question
        from encounter_core.tools.context import ToolContext

        class Fake:
            def __init__(self):
                self.token_usage = {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55, "calls": 3}

            def chat(self, msgs, tools=None):
                self.token_usage = {"prompt_tokens": 80, "completion_tokens": 9, "total_tokens": 89, "calls": 4}
                call = {"id": "t", "type": "function", "function": {
                    "name": "answer_question", "arguments": json.dumps({"option": "A"})}}
                return mock.Mock(content=None, tool_calls=[call])

        ctx = ToolContext(backend={"case_id": "e", "ecg_encounter": {}}, encounter={})
        ctx.modality = "ecg"
        rec = run_followup_question(ctx, Fake(), [])
        self.assertEqual(rec["token_usage"]["total_tokens"], 34)
        self.assertEqual(rec["token_usage"]["calls"], 1)

class ResumeTests(unittest.TestCase):
    def test_latest_picks_newest_unfinished_exact_stem(self):
        import os
        import tempfile
        from pathlib import Path
        from encounter_core.runner.run_encounter import _resolve_resume

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            stem = "echo_oracle_run_llm_llm_diagnosis_llm-m_vlm-m"
            def make(name, status, t):
                f = d / name
                f.write_text(json.dumps({"run_config": {"status": status}}) + "\n")
                os.utime(f, (t, t))
                return f
            make(f"{stem}_20261111T000000Z.jsonl", "aborted", 1)
            want = make(f"{stem}_20261111T010000Z.jsonl", "aborted", 2)
            make(f"{stem}_20261111T020000Z.jsonl", "complete", 3)
            make(f"{stem}_nostruct_20261111T030000Z.jsonl", "aborted", 4)  # other settings
            self.assertEqual(_resolve_resume(Path("latest"), d, stem), want)
            with self.assertRaises(SystemExit):
                _resolve_resume(Path("latest"), d, stem + "_nostruct_x")


class RequestLabsTests(unittest.TestCase):
    """request_labs: this visit's labs, drawn before the study (2026-11)."""

    def _ctx(self, results):
        from encounter_core.tools.context import ToolContext
        return ToolContext(backend={"current_labs": {"results": results}}, encounter={})

    def test_returns_requested_and_not_resulted(self):
        from encounter_core.tools.mimic_tools import request_labs
        ctx = self._ctx({"troponin": [{"test": "Troponin T", "value": 0.5, "unit": "ng/mL",
                                       "ref_low": 0.0, "ref_high": 0.01, "abnormal": True,
                                       "hours_after_arrival": 1.0}]})
        out = request_labs(ctx, tests=["troponin", "d_dimer"])["content"]
        self.assertIn("Troponin T: 0.5 ng/mL (ref 0–0.01) ABNORMAL", out)
        self.assertIn("D-dimer: not resulted", out)

    def test_unknown_tests_only_is_error(self):
        from encounter_core.tools.mimic_tools import request_labs
        out = request_labs(self._ctx({}), tests=["xray"])
        self.assertEqual(out.get("status"), "error")

    def test_tool_listed_and_get_labs_off(self):
        from encounter_core.tools import registry
        self.assertIn("request_labs", registry.CHART_TOOLS)
        self.assertNotIn("get_labs", registry.CHART_TOOLS)
        names = [s["function"]["name"] for s in registry.get_tool_schemas()]
        self.assertIn("request_labs", names)
        self.assertNotIn("get_labs", names)

    def test_window_stops_at_study_and_24h(self):
        import pandas as pd
        from encounter_core.build_current_labs import current_labs
        b = {"subject_id": 1,
             "mimic_snapshot": {"index_visit": {"edregtime": "2100-01-01T00:00:00",
                                                "admittime": "2100-01-01T03:00:00"}},
             "mimic_linkage": {"study_datetime": "2100-01-03T00:00:00"}}
        labs = pd.DataFrame([
            {"subject_id": 1, "itemid": 51003, "charttime": pd.Timestamp("2100-01-01T02:00"),
             "value": "0.02", "valuenum": 0.02, "valueuom": "ng/mL", "ref_range_lower": 0,
             "ref_range_upper": 0.01, "flag": "abnormal"},
            {"subject_id": 1, "itemid": 50963, "charttime": pd.Timestamp("2100-01-02T06:00"),
             "value": "900", "valuenum": 900, "valueuom": "pg/mL", "ref_range_lower": 0,
             "ref_range_upper": 125, "flag": "abnormal"},
        ])
        r = current_labs(b, labs)["results"]
        self.assertIn("troponin", r)          # 2 h after arrival
        self.assertNotIn("nt_probnp", r)      # 30 h after arrival: past the 24 h cap


class PromptReviewFixesTests(unittest.TestCase):
    """2026-11-17 prompt review: echo referral shown, CXR/ECG objective hidden."""

    def test_referral_echo_only(self):
        from encounter_core.runner.prompts import format_physician_system
        es = {"demographics": "70-year-old male", "chief_complaint": "Chest pain",
              "physician_objective": "Determine aortic valve function."}
        self.assertIn("Referral question: Determine aortic valve function.",
                      format_physician_system(es, modality="echo"))
        for m in ("cxr", "ecg"):
            self.assertNotIn("Determine aortic valve", format_physician_system(es, modality=m))

    def test_submit_has_no_objective_wording(self):
        from encounter_core.tools.registry import _SCHEMA_DIAGNOSIS_SUBMIT
        self.assertNotIn("objective", json.dumps(_SCHEMA_DIAGNOSIS_SUBMIT))


if __name__ == "__main__":
    unittest.main()
