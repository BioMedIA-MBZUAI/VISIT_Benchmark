"""Tests for the workflow fixes: Responses instructions, API retry and abort,
run summary, Tier 1 provenance, atomic nnU-Net output, and HD95."""

from __future__ import annotations

import io
import os
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_all_cases  # noqa: E402
from cancer_agentic import api_errors, physician, segmentation  # noqa: E402


class ResponsesInstructionsTests(unittest.TestCase):
    MESSAGES = [
        {"role": "system", "content": "You are the physician. Submit last."},
        {"role": "user", "content": "Assess the case."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_ct_scan", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]

    def test_instructions_are_returned_after_the_first_turn(self) -> None:
        instructions, items = physician._responses_input(self.MESSAGES, start=2)
        self.assertEqual(instructions, "You are the physician. Submit last.")
        self.assertEqual([i.get("type") for i in items], ["function_call_output"])

    def test_every_request_carries_instructions_with_previous_response_id(self) -> None:
        client = MagicMock()
        client.responses.create.return_value = {"id": "r2", "output": [], "usage": None}
        physician._responses_turn(
            client, "gpt-6.1-terra", self.MESSAGES, [], {},
            previous_response_id="r1", sent_count=2,
        )
        kwargs = client.responses.create.call_args.kwargs
        self.assertEqual(kwargs["previous_response_id"], "r1")
        self.assertEqual(kwargs["instructions"], "You are the physician. Submit last.")


def _http_error(code: int, body: str = "{}") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(body.encode()))


class _Response:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self) -> bytes:
        return self._payload


class ClaudeMessagesRetryTests(unittest.TestCase):
    OPTIONS = {"base_url": "https://x/v1", "api_key": "k", "claude_effort": "low"}
    MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    OK = {"content": [{"type": "text", "text": "done"}], "usage": {"input_tokens": 1, "output_tokens": 1}}

    def _turn(self, side_effect):
        with patch("urllib.request.urlopen", side_effect=side_effect) as opened, \
                patch.object(api_errors, "sleep") as slept:
            try:
                message = physician._claude_messages_turn("m", self.MESSAGES, [], self.OPTIONS)
            except Exception as exc:  # noqa: BLE001
                return exc, opened, slept
        return message, opened, slept

    def test_overload_and_rate_limit_are_retried(self) -> None:
        message, opened, slept = self._turn([_http_error(529), _http_error(429), _Response(self.OK)])
        self.assertEqual(message.content, "done")
        self.assertEqual(opened.call_count, 3)
        self.assertEqual(slept.call_count, 2)

    def test_gives_up_after_the_attempt_limit(self) -> None:
        error, opened, _ = self._turn([_http_error(529)] * api_errors.MAX_ATTEMPTS)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(opened.call_count, api_errors.MAX_ATTEMPTS)

    def test_exhausted_credit_is_fatal_and_not_retried(self) -> None:
        body = '{"error":{"message":"Your credit balance is too low to access the Anthropic API."}}'
        error, opened, slept = self._turn([_http_error(400, body)])
        self.assertIsInstance(error, api_errors.FatalAPIError)
        self.assertEqual(opened.call_count, 1)
        slept.assert_not_called()

    def test_bad_key_is_fatal(self) -> None:
        error, _, _ = self._turn([_http_error(401)])
        self.assertIsInstance(error, api_errors.FatalAPIError)

    def test_plain_bad_request_is_not_retried_and_not_fatal(self) -> None:
        error, opened, _ = self._turn([_http_error(400, '{"error":{"message":"bad schema"}}')])
        self.assertNotIsInstance(error, api_errors.FatalAPIError)
        self.assertEqual(opened.call_count, 1)


class ErrorClassificationTests(unittest.TestCase):
    def test_fatal_markers_and_statuses(self) -> None:
        self.assertTrue(api_errors.is_fatal_api_error(RuntimeError("Your credit balance is too low")))
        self.assertTrue(api_errors.is_fatal_api_error(_Status(401)))
        self.assertTrue(api_errors.is_fatal_api_error(_Status(403)))
        self.assertFalse(api_errors.is_fatal_api_error(_Status(529)))
        self.assertFalse(api_errors.is_fatal_api_error(RuntimeError("segmentation failed")))

    def test_backoff_grows_and_honours_retry_after(self) -> None:
        self.assertEqual(api_errors.backoff_seconds(1, retry_after="7"), 7.0)
        self.assertLess(api_errors.backoff_seconds(1), api_errors.backoff_seconds(4))


class _Status(Exception):
    def __init__(self, code: int) -> None:
        super().__init__("denied")
        self.status_code = code


class RunSummaryTests(unittest.TestCase):
    def _write(self, rows: list[dict]) -> Path:
        directory = Path(tempfile.mkdtemp())
        path = directory / "run.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return path

    def test_error_then_success_counts_once_and_timeout_is_not_submitted(self) -> None:
        path = self._write([
            {"record_type": "run_config"},
            {"record_type": "case", "case_id": "A", "submitted": False, "error": "credit"},
            {"record_type": "case", "case_id": "A", "submitted": True},
            {"record_type": "case", "case_id": "B", "submitted": False, "skipped": True, "error": "t"},
            {"record_type": "case", "case_id": "C", "submitted": False, "error": "boom"},
        ])
        state = run_all_cases._run_state(path)
        self.assertEqual(state["submitted"], ["A"])
        self.assertEqual(state["timed_out"], ["B"])
        self.assertEqual(state["failed"], ["C"])
        self.assertEqual(state["error_rows"], 3)

    def test_effort_and_api_are_recorded_for_every_provider(self) -> None:
        self.assertEqual(run_all_cases._reasoning_effort({"claude_effort": "low"}), "low")
        self.assertEqual(run_all_cases._reasoning_effort({"reasoning_effort": "low", "use_responses": True}), "low")
        self.assertEqual(run_all_cases._reasoning_effort({"extra_body": {"reasoning_effort": "none"}}), "none")
        # The local Qwen physician now runs at low unless QWEN_REASONING_EFFORT says otherwise.
        with patch.dict(os.environ, {"QWEN_REASONING_EFFORT": ""}):
            self.assertEqual(run_all_cases._reasoning_effort(None), "low")
        with patch.dict(os.environ, {"QWEN_REASONING_EFFORT": "default"}):
            self.assertIsNone(run_all_cases._reasoning_effort(None))
        self.assertEqual(run_all_cases._llm_api({"claude_effort": "low"}), "messages")
        self.assertEqual(run_all_cases._llm_api({"use_responses": True}), "responses")
        self.assertEqual(run_all_cases._llm_api(None), "chat_completions")


class BatchAbortTests(unittest.TestCase):
    def _run(self, error: Exception, extra: list[str] | None = None):
        directory = Path(tempfile.mkdtemp())
        output = directory / "run.jsonl"
        cases = [SimpleNamespace(case_id=f"C{i}") for i in range(8)]
        argv = ["run_all_cases.py", "--output", str(output)] + (extra or [])
        with patch.object(sys, "argv", argv), \
                patch.object(run_all_cases, "select_cases", return_value=(cases, [])), \
                patch.object(run_all_cases, "EncounterContext", MagicMock()), \
                patch.object(run_all_cases, "run_llm_physician", side_effect=error), \
                patch.object(run_all_cases, "_partial_encounter", return_value={}), \
                patch.object(run_all_cases, "get_profile", MagicMock()):
            with self.assertRaises(SystemExit) as stop:
                run_all_cases.main()
        rows = [json.loads(l) for l in output.read_text().splitlines() if l.strip()]
        summary = json.loads(output.with_name("run_summary.json").read_text())
        return stop.exception.code, [r for r in rows if r.get("record_type") == "case"], summary

    def test_batch_stops_after_consecutive_errors(self) -> None:
        code, cases, summary = self._run(RuntimeError("boom"), ["--max-consecutive-errors", "3"])
        self.assertEqual(code, 2)
        self.assertEqual(len(cases), 3)  # not one error row for each of the 8 cases
        self.assertIn("in a row", summary["aborted"])

    def test_exhausted_credit_stops_at_once_and_logs_no_error_row(self) -> None:
        code, cases, summary = self._run(RuntimeError("Your credit balance is too low"))
        self.assertEqual(code, 2)
        self.assertEqual(cases, [])
        self.assertIn("fatal API error", summary["aborted"])


class AtomicNnunetOutputTests(unittest.TestCase):
    def _call(self, completed_returncode: int, create_partial: bool):
        root = Path(tempfile.mkdtemp())
        model_dir = root / "model"
        (model_dir / "fold_all").mkdir(parents=True)
        (model_dir / "fold_all" / "checkpoint_best.pth").write_text("x")
        config = {"tumors": {"model_dir": str(model_dir), "canonical_name": "n"}}
        out_dir = root / "out" / "segmentations" / "CASE"
        out_dir.mkdir(parents=True)

        def fake_run(command, **kwargs):
            partial = Path(command[command.index("--output") + 1])
            if create_partial:
                partial.write_text("mask")
            return SimpleNamespace(returncode=completed_returncode, stdout="", stderr="crash")

        with patch.dict(segmentation.MODEL_CONFIG, config, clear=True), \
                patch.object(segmentation, "run_command", side_effect=fake_run), \
                patch.object(segmentation.shutil, "which", return_value="/usr/bin/conda"):
            try:
                result = segmentation.run_segmentation(
                    kind="tumors", case_id="CASE", ct_path=root / "ct.nii.gz",
                    output_root=root / "out", conda_env="e", device="cpu", timeout_seconds=60,
                )
            except RuntimeError as exc:
                result = exc
        return result, out_dir

    def test_success_renames_the_partial_file(self) -> None:
        result, out_dir = self._call(0, True)
        self.assertEqual(result, out_dir / "tumors.nii.gz")
        self.assertTrue((out_dir / "tumors.nii.gz").is_file())
        self.assertFalse((out_dir / "tumors.partial.nii.gz").exists())

    def test_failure_leaves_no_file_for_the_cache_to_reuse(self) -> None:
        result, out_dir = self._call(1, True)
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(list(out_dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
