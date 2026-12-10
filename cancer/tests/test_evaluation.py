import json
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from cancer_agentic.evaluation.judge import (
    JudgeConfig,
    JudgeError,
    LLMJudge,
    extract_json,
    parse_judge_spec,
)
from cancer_agentic.evaluation.schema import FIELD_KEYS
from cancer_agentic.evaluation.stats import bootstrap_ci, cohen_kappa
from cancer_agentic.evaluation.tier2 import (
    aggregate,
    extract_reference,
    judge_candidate,
    normalise_extraction,
)

SPACING = (1.0, 1.0, 1.0)  # 1 voxel = 0.001 mL


def save_mask(path: Path, data: np.ndarray, spacing=SPACING) -> Path:
    affine = np.diag([*spacing, 1.0])
    nib.save(nib.Nifti1Image(data.astype(np.uint8), affine), str(path))
    return path


def blob(shape, corner, size):
    mask = np.zeros(shape, dtype=bool)
    x, y, z = corner
    mask[x : x + size, y : y + size, z : z + size] = True
    return mask


class StatsTests(unittest.TestCase):
    def test_bootstrap_interval_contains_mean_and_skips_none(self):
        result = bootstrap_ci([0.2, 0.4, None, 0.6, 0.8])
        self.assertEqual(result["n"], 4)
        self.assertAlmostEqual(result["value"], 0.5)
        self.assertLessEqual(result["low"], 0.5)
        self.assertGreaterEqual(result["high"], 0.5)

    def test_kappa(self):
        self.assertAlmostEqual(cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]), 1.0)
        self.assertAlmostEqual(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)


class FakeClient:
    """Stands in for an OpenAI client; replies come from a queue of strings."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls += 1
        content = self.replies.pop(0)
        message = type("M", (), {"content": content})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


def extraction_reply(**stated):
    fields = {}
    for key in FIELD_KEYS:
        spec = stated.get(key)
        fields[key] = (
            {"stated": True, "value": spec[0], "assessable_from_single_ct": spec[1],
             "evidence": spec[0]}
            if spec else {"stated": False, "value": "", "assessable_from_single_ct": False,
                          "evidence": ""}
        )
    return json.dumps({"reference_type": "diagnostic_imaging_report", "fields": fields})


class TokenUsageTests(unittest.TestCase):
    def test_usage_counts_accept_chat_and_responses_names(self):
        from cancer_agentic.physician import add_token_usage, empty_token_usage, usage_counts

        self.assertEqual(
            usage_counts({
                "input_tokens": 8,
                "output_tokens": 2,
                "input_tokens_details": {"cached_tokens": 3},
            }),
            {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10, "cached_tokens": 3},
        )
        self.assertIsNone(usage_counts(None))
        self.assertEqual(
            usage_counts({
                "input_tokens": 10,
                "output_tokens": 4,
                "cache_read_input_tokens": 6,
                "cache_creation_input_tokens": 2,
            }),
            {
                "prompt_tokens": 18,
                "completion_tokens": 4,
                "total_tokens": 22,
                "cached_tokens": 6,
                "cache_write_tokens": 2,
            },
        )
        total = empty_token_usage()
        add_token_usage(total, {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})
        add_token_usage(total, None)
        self.assertEqual(total["prompt_tokens"], 3)
        self.assertEqual(total["calls"], 1)
        self.assertEqual(total["calls_missing_usage"], 1)

    def test_judge_keeps_server_usage(self):
        judge = LLMJudge(
            JudgeConfig(name="j", model="m"),
            client=_UsageClient(['{"ok": true}']),
        )
        judge.ask_json("system", "user")
        self.assertEqual(judge.token_usage["prompt_tokens"], 11)
        self.assertEqual(judge.token_usage["completion_tokens"], 5)
        self.assertEqual(judge.token_usage["total_tokens"], 16)
        self.assertEqual(judge.token_usage["calls"], 1)


class _UsageClient(FakeClient):
    def create(self, **kwargs):
        response = super().create(**kwargs)
        response.usage = {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
        return response


class JudgeTests(unittest.TestCase):
    def make_judge(self, replies, cache=None):
        return LLMJudge(JudgeConfig(name="j", model="m"), cache, client=FakeClient(replies))

    def test_extract_json_handles_fences_and_prose(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('Sure: {"a": {"b": 2}} done'), {"a": {"b": 2}})
        with self.assertRaises(ValueError):
            extract_json("no json here")

    def test_parse_judge_spec(self):
        c = parse_judge_spec("q=qwen3.8-27b-32k")
        self.assertEqual((c.name, c.model), ("q", "qwen3.8-27b-32k"))
        c = parse_judge_spec("g=gpt-x@http://host:1/v1")
        self.assertEqual((c.model, c.base_url), ("gpt-x", "http://host:1/v1"))
        with self.assertRaises(ValueError):
            parse_judge_spec("nonsense")

    def test_hosted_judge_presets_use_their_own_api(self):
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            with self.assertRaises(ValueError):
                parse_judge_spec("terra=gpt-6.1-terra")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai-test-key"}):
            sol = parse_judge_spec("terra=gpt-6.1-terra")
        self.assertEqual(sol.model, "gpt-6.1-terra")
        self.assertEqual(sol.base_url, "https://api.openai.com/v1")
        self.assertEqual(sol.api_key, "openai-test-key")
        self.assertEqual(sol.provider, "gpt")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-test-key"}):
            claude = parse_judge_spec("c=claude-opus-5-5")
        self.assertEqual(claude.base_url, "https://api.anthropic.com/v1")
        self.assertEqual(claude.provider, "claude")
        local = parse_judge_spec("q=Qwen/Qwen3.8-27B")
        self.assertEqual(local.provider, "local")
        self.assertEqual(local.api_key, "ollama")

    def test_extraction_marks_scorable_and_usable(self):
        reply = extraction_reply(
            lesion_location=("segment 7", True),
            treatment_related_changes=("regression vs prior", False),
        )
        entry = extract_reference(self.make_judge([reply]), "report text")
        self.assertTrue(entry["usable"])
        self.assertEqual(entry["scorable_fields"], ["lesion_location"])
        self.assertFalse(entry["fields"]["treatment_related_changes"]["scorable"])

    def test_reference_with_only_non_assessable_findings_is_unusable(self):
        reply = extraction_reply(lesion_count=("4 lesions, partly regressed vs prior", False))
        self.assertFalse(extract_reference(self.make_judge([reply]), "x")["usable"])

    def test_invalid_reply_is_retried_then_succeeds_and_failure_raises(self):
        judge = self.make_judge(["not json", extraction_reply(lesion_count=("3", True))])
        self.assertTrue(extract_reference(judge, "x")["usable"])
        self.assertEqual(judge.client.calls, 2)
        failing = self.make_judge(["bad"] * 3)
        with self.assertRaises(JudgeError):
            extract_reference(failing, "x")

    def test_cache_avoids_a_second_call_and_survives_reload(self):
        cache = Path(tempfile.mkdtemp()) / "cache.jsonl"
        reply = extraction_reply(lesion_count=("3", True))
        first = self.make_judge([reply], cache)
        extract_reference(first, "same report")
        second = self.make_judge([], cache)  # no replies left: must hit the cache
        extract_reference(second, "same report")
        self.assertEqual(second.client.calls, 0)

    def test_judge_candidate_requires_one_verdict_per_finding(self):
        extraction = normalise_extraction(json.loads(extraction_reply(
            lesion_count=("3", True), lesion_location=("segment 7", True))))
        short = json.dumps({"verdicts": [{"key": "lesion_count", "verdict": "supported"}]})
        good = json.dumps({"verdicts": [
            {"key": "lesion_count", "verdict": "contradicted", "candidate_evidence": "6", "reason": "r"},
            {"key": "lesion_location", "verdict": "supported", "candidate_evidence": "S7", "reason": "r"},
        ]})
        judge = self.make_judge([short, good])
        verdicts = judge_candidate(judge, extraction, "candidate")
        self.assertEqual([v["verdict"] for v in verdicts], ["contradicted", "supported"])
        self.assertEqual(judge.client.calls, 2)


class AggregationTests(unittest.TestCase):
    def test_recall_contradictions_and_paired_difference(self):
        extractions = {
            c: normalise_extraction(json.loads(extraction_reply(
                lesion_count=("3", True), lesion_location=("segment 7", True))))
            for c in ("A", "B")
        }
        extractions["C"] = normalise_extraction(json.loads(extraction_reply()))  # unusable

        def row(system, case, v1, v2):
            return {"system": system, "judge": "j", "case_id": case, "verdicts": [
                {"key": "lesion_count", "verdict": v1},
                {"key": "lesion_location", "verdict": v2}]}

        judgments = [
            row("agent", "A", "supported", "supported"),
            row("agent", "B", "contradicted", "partially_supported"),
            row("nv", "A", "not_mentioned", "supported"),
            row("nv", "B", "not_mentioned", "not_mentioned"),
        ]
        summary = aggregate(judgments, reference_extraction=extractions)
        self.assertEqual(summary["n_usable_cases"], 2)
        agent = summary["systems"]["agent"]["j"]
        self.assertAlmostEqual(agent["strict_recall_by_case"]["value"], 0.5)   # (1.0 + 0)/2
        self.assertAlmostEqual(agent["lenient_recall_by_case"]["value"], 0.75)  # (1.0 + 0.5)/2
        self.assertAlmostEqual(agent["contradiction_rate_by_case"]["value"], 0.25)
        self.assertEqual(agent["by_field"]["lesion_count"]["contradicted"], 1)
        diff = summary["paired_differences"]["agent minus nv"]["j"]["strict_recall"]
        self.assertAlmostEqual(diff["value"], 0.5 - 0.25)

    def test_judge_agreement_between_two_judges(self):
        extractions = {"A": normalise_extraction(json.loads(extraction_reply(
            lesion_count=("3", True), lesion_location=("s7", True))))}
        def row(judge, v):
            return {"system": "s", "judge": judge, "case_id": "A", "verdicts": [
                {"key": "lesion_count", "verdict": v[0]}, {"key": "lesion_location", "verdict": v[1]}]}
        summary = aggregate(
            [row("j1", ("supported", "contradicted")), row("j2", ("supported", "supported"))],
            reference_extraction=extractions)
        agreement = summary["judge_agreement"]["s: j1 vs j2"]
        self.assertEqual(agreement["n_findings"], 2)
        self.assertAlmostEqual(agreement["raw_agreement"], 0.5)


if __name__ == "__main__":
    unittest.main()


class JudgeEffortTests(unittest.TestCase):
    def test_every_judge_defaults_to_low_effort(self) -> None:
        import os
        from unittest.mock import patch

        from cancer_agentic.evaluation.judge import LLMJudge, parse_judge_spec

        env = {"OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "k", "GEMINI_API_KEY": "k",
               "JUDGE_REASONING_EFFORT": ""}
        with patch.dict(os.environ, env):
            specs = ["qwen=Qwen/Qwen3.8-27B", "terra=gpt-6.1-terra",
                     "sonnet=claude-sonnet-5-5", "gemini=gemini-3.8-flash"]
            configs = [parse_judge_spec(s) for s in specs]
        self.assertEqual([c.reasoning_effort for c in configs], ["low"] * 4)
        self.assertEqual([c.provider for c in configs], ["local", "gpt", "claude", "gemini"])

        sent = []

        class Completions:
            def create(self, **kw):
                sent.append(kw)
                msg = type("M", (), {"content": '{"ok": true}'})()
                return type("R", (), {"choices": [type("C", (), {"message": msg})()], "usage": None})()

        client = type("Client", (), {"chat": type("Chat", (), {"completions": Completions()})()})()
        for config in (configs[0], configs[1], configs[3]):
            LLMJudge(config, client=client).ask_json("s", "u")
        self.assertEqual(sent[0]["extra_body"], {"reasoning_effort": "low"})
        self.assertEqual(sent[1]["extra_body"], {"reasoning_effort": "low"})
        self.assertEqual(sent[2]["reasoning_effort"], "low")

        judge = LLMJudge(configs[2])
        with patch.object(LLMJudge, "_claude_messages", return_value=('{"ok": true}', None)) as call:
            self.assertEqual(judge.ask_json("s", "u"), {"ok": True})
        call.assert_called_once()
