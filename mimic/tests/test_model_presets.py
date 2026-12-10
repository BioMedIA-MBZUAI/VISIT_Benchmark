"""Tests for provider-specific encounter model presets."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from encounter_core.runner.llm_client import ChatClient, build_chat_client
from encounter_core.runner.model_presets import (
    chat_client_options,
    resolve_llm_model,
)


class TestTokenUsage(unittest.TestCase):
    def test_chat_records_vllm_usage(self) -> None:
        client = ChatClient(model="Qwen/Qwen3.8-27B", api_key="local", base_url="http://127.0.0.1:9/v1")

        def fake_post(url, payload):
            return {
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
            }

        client._post_json = fake_post  # type: ignore[method-assign]
        message = client.chat([{"role": "user", "content": "hi"}], tools=None)
        self.assertEqual(message.usage["total_tokens"], 26)
        self.assertEqual(client.token_usage["prompt_tokens"], 20)
        self.assertEqual(client.token_usage["completion_tokens"], 6)
        self.assertEqual(client.token_usage["calls"], 1)

    def test_missing_usage_is_not_stored_as_zero(self) -> None:
        client = ChatClient(model="Qwen/Qwen3.8-27B", api_key="local", base_url="http://127.0.0.1:9/v1")
        client._post_json = lambda url, payload: {  # type: ignore[method-assign]
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        }
        message = client.chat([{"role": "user", "content": "hi"}], tools=None)
        self.assertIsNone(message.usage)
        self.assertEqual(client.token_usage["calls"], 0)
        self.assertEqual(client.token_usage["total_tokens"], 0)
        self.assertEqual(client.token_usage["calls_missing_usage"], 1)

    def test_cached_tokens_are_a_subset_of_input(self) -> None:
        from encounter_core.runner.llm_client import usage_counts

        usage = usage_counts({
            "input_tokens": 100,
            "output_tokens": 4,
            "input_tokens_details": {"cached_tokens": 80},
        })
        assert usage is not None
        self.assertEqual(usage["prompt_tokens"], 100)
        self.assertEqual(usage["cached_tokens"], 80)

    def test_vision_runner_keeps_a_usage_block(self) -> None:
        from encounter_core.runner.vlm_client import build_vlm_responder

        runner, model, backend = build_vlm_responder("openai", "Qwen/Qwen3.5-9B")
        self.assertEqual(model, "Qwen/Qwen3.5-9B")
        self.assertEqual(backend, "openai")
        self.assertEqual(runner.token_usage["calls"], 0)  # type: ignore[attr-defined]


if __name__ == "__main__":
    unittest.main()
