"""Unit tests for deterministic encounter trace evaluation."""

from __future__ import annotations

import unittest

from encounter_core.eval.trace_eval import score_trace_case, score_traces


def _call(tool: str, status: str, **args: object) -> dict[str, object]:
    return {"tool": tool, "args": args, "result": {"status": status, "content": ""}}


class TestTraceCase(unittest.TestCase):
    def test_visit_context_may_precede_patient(self) -> None:
        record = {
            "case_id": "echo-valid",
            "modality": "echo",
            "tool_log": [
                _call("get_visit_context", ""),
                _call("ask_patient", "", question="What brings you in today?"),
                _call("access_history", ""),
                _call("order_echo", "ordered"),
                _call("read_echo", "read"),
                _call("submit_diagnosis", "submitted"),
            ],
        }
        result = score_trace_case(record, outcome_correct=True)
        self.assertTrue(result["trace_valid"])
        self.assertTrue(result["constraints"]["patient_before_imaging"])
        self.assertEqual(result["combined_trace_outcome_score"], 98.0)

    def test_imaging_before_patient_is_invalid(self) -> None:
        record = {
            "case_id": "cxr-early-order",
            "modality": "cxr",
            "tool_log": [
                _call("get_visit_context", ""),
                _call("order_cxr", "ordered"),
                _call("ask_patient", "", question="When did the cough start?"),
                _call("read_cxr", "read"),
                _call("submit_diagnosis", "submitted"),
            ],
        }
        result = score_trace_case(record)
        self.assertFalse(result["trace_valid"])
        self.assertFalse(result["constraints"]["patient_before_imaging"])
        self.assertTrue(result["constraints"]["order_before_read"])

    def test_chart_order_in_middle_is_flexible(self) -> None:
        base = [
            _call("get_visit_context", ""),
            _call("ask_patient", "", question="What brings you in today?"),
        ]
        end = [
            _call("order_ecg", "ordered"),
            _call("read_ecg", "read"),
            _call("submit_diagnosis", "submitted"),
        ]
        a = score_trace_case(
            {
                "case_id": "a",
                "modality": "ecg",
                "tool_log": base
                + [_call("request_labs", ""), _call("access_history", "")]
                + end,
            }
        )
        b = score_trace_case(
            {
                "case_id": "b",
                "modality": "ecg",
                "tool_log": base
                + [_call("access_history", ""), _call("request_labs", "")]
                + end,
            }
        )
        self.assertTrue(a["trace_valid"])
        self.assertTrue(b["trace_valid"])
        self.assertEqual(a["process_score"], b["process_score"])

    def test_wrong_modality_is_penalized(self) -> None:
        record = {
            "case_id": "wrong-study",
            "modality": "echo",
            "tool_log": [
                _call("ask_patient", "", question="How are you feeling?"),
                _call("order_cxr", "not_available"),
                _call("order_echo", "ordered"),
                _call("read_echo", "read"),
                _call("submit_diagnosis", "submitted"),
            ],
        }
        result = score_trace_case(record)
        self.assertTrue(result["trace_valid"])
        self.assertEqual(result["wrong_modality_orders"], ["order_cxr"])
        self.assertLess(result["component_points"]["action_relevance"], 15.0)

    def test_missing_trace_scores_zero(self) -> None:
        result = score_trace_case({"case_id": "failed", "modality": "cxr", "tool_log": []})
        self.assertTrue(result["applicable"])
        self.assertFalse(result["trace_available"])
        self.assertEqual(result["process_score"], 0.0)

    def test_route_only_is_excluded(self) -> None:
        result = score_trace_case(
            {
                "case_id": "route",
                "modality": "echo",
                "eval_mode": "routing_only",
                "route_only": True,
                "tool_log": [],
            }
        )
        self.assertFalse(result["applicable"])


class TestTraceAggregate(unittest.TestCase):
    def test_outcome_trace_matrix(self) -> None:
        valid = {
            "case_id": "valid",
            "modality": "echo",
            "tool_log": [
                _call("get_visit_context", ""),
                _call("ask_patient", "", question="What happened?"),
                _call("order_echo", "ordered"),
                _call("read_echo", "read"),
                _call("submit_diagnosis", "submitted"),
            ],
        }
        invalid = {"case_id": "invalid", "modality": "echo", "tool_log": []}
        result = score_traces([valid, invalid], outcomes=[True, False])
        self.assertEqual(result["n_valid_traces"], 1)
        self.assertEqual(result["outcome_trace_matrix"]["correct_good_trace"], 1)
        self.assertEqual(result["outcome_trace_matrix"]["incorrect_poor_trace"], 1)
        self.assertIn("accuracy", result)
        self.assertIn("macro_f1", result)
        self.assertIn("weighted_f1", result)


if __name__ == "__main__":
    unittest.main()
