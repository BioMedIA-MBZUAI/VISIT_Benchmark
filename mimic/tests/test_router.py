"""Tests for provider-specific routing request options."""

from __future__ import annotations

import unittest
from typing import Any

from encounter_core.runner.llm_client import ChatMessage
from encounter_core.runner.router import run_router


class _FakeChatClient:
    def __init__(self, model: str) -> None:
        self.model = model
        self.requests: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatMessage:
        self.requests.append(
            {
                "messages": messages,
                "tools": tools,
                "extra_body": extra_body,
            }
        )
        return ChatMessage(
            role="assistant",
            content='{"specialty":"cardiology","reason":"cardiac symptoms"}',
        )


class TestRouterProviderOptions(unittest.TestCase):
    def test_non_qwen_model_does_not_receive_qwen_thinking_controls(self) -> None:
        client = _FakeChatClient("zai-org/GLM-4.6V-Flash")
        result = run_router(
            client,  # type: ignore[arg-type]
            {"chief_complaint": "chest pain", "opening_statement": "Pressure"},
            max_questions=0,
        )

        self.assertEqual(result["specialty"], "cardiology")
        request = client.requests[0]
        self.assertNotIn("chat_template_kwargs", request["extra_body"])
        self.assertNotIn(
            "/no_think",
            " ".join(str(message["content"]) for message in request["messages"]),
        )

    def test_qwen_retains_no_think_controls(self) -> None:
        client = _FakeChatClient("Qwen/Qwen3.8-27B")
        run_router(
            client,  # type: ignore[arg-type]
            {"chief_complaint": "chest pain", "opening_statement": "Pressure"},
            max_questions=0,
        )

        request = client.requests[0]
        self.assertEqual(
            request["extra_body"]["chat_template_kwargs"],
            {"enable_thinking": False},
        )
        self.assertIn(
            "/no_think",
            " ".join(str(message["content"]) for message in request["messages"]),
        )

    def test_qwen_thinking_run_keeps_thinking(self) -> None:
        client = _FakeChatClient("Qwen/Qwen3.8-27B")
        client.extra_body = {"chat_template_kwargs": {"enable_thinking": True}}
        run_router(
            client,  # type: ignore[arg-type]
            {"chief_complaint": "chest pain", "opening_statement": "Pressure"},
            max_questions=0,
        )

        request = client.requests[0]
        self.assertNotIn("chat_template_kwargs", request["extra_body"])
        self.assertNotIn("response_format", request["extra_body"])
        self.assertNotIn(
            "/no_think",
            " ".join(str(message["content"]) for message in request["messages"]),
        )


if __name__ == "__main__":
    unittest.main()
