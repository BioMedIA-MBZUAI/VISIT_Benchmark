"""A fake OpenAI-compatible server on 127.0.0.1, for the encounter tests.

A real HTTP server (a thread of the test process), so episodes in threads
and batches in other processes can use it. Answers depend only on the
request, never on order or timing, so runs with any number of workers get
the same answers:

- GET /v1/models lists the served names with their max_model_len;
- a chat request with tools: get_time is offered -> a get_time call (the
  synthetic tool of a server check); else no tool result in the history yet -> an
  ask_patient call; else -> submit_report with a complete report;
- a chat request without tools (the patient) -> a short answer.

text_first makes the physician's first answer plain text, so the runner
sends its runtime feedback. Behaviour switches for server checks: refuse a system message after the
first (HTTP 400, as vLLM does for such templates); thinking per
chat_template_kwargs (reasoning text only with enable_thinking true),
per chat_template_kwargs reasoning_effort ("effort": always some, shorter at
none), always, never or inside content; tool calls as text in content. delay_s
holds each chat answer so that requests overlap; max_in_flight records how
many were answered at once. Synthetic data only.

For a client thinking budget (Nemotron Nano v2, thinking "nano_content"):
budget_cut "in_thinking", "after_think_end" or "in_toolcall" makes every
thinking physician chat answer stop at max_tokens (finish_reason length):
without </think>, after it, or inside the <TOOLCALL> block (which the
continuation then finishes); POST /tokenize with messages gives PROMPT_TOKENS token
ids whose first id names the request (so /v1/completions can answer it),
with a prompt one id per word; POST /v1/completions continues it with a
<TOOLCALL> block (continuation "toolcall"), a block that does not parse
("bad_json"), plain text ("text"), text cut at max_tokens ("length") or
HTTP 500 ("error").
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from case_fixtures import report_arguments


# The first token id of a tokenized chat prompt names it (CHAT_PROMPT_ID + its index).
CHAT_PROMPT_ID = 100000
PROMPT_TOKENS = 50


class _Server(ThreadingHTTPServer):
    # Room for every connection of two parallel batches at once.
    request_queue_size = 64
    daemon_threads = True


def glm_value(value: Any) -> str:
    """A value as GLM's template writes it: text as is, anything else as JSON."""

    return value if isinstance(value, str) else json.dumps(value)


def glm_call_text(kind: str, name: str, arguments: dict[str, Any]) -> str:
    """A GLM tool call written as text, without the <tool_call> the server's parser needs."""

    pairs = "".join(f"<arg_key>{key}</arg_key>\n<arg_value>{glm_value(value)}</arg_value>\n"
                    for key, value in arguments.items())

    if kind == "early_close":
        pairs = pairs.replace("<arg_key>", "</tool_call>", 1)

    text = f"I will call {name} now.\n<|begin_of_box|>{name}\n{pairs}</tool_call>"

    if kind == "two":
        text += f"\n<|begin_of_box|>{name}\n{pairs}</tool_call>"

    return text


def glm_early_close_raw(name: str, arguments: dict[str, Any], kind: str) -> str:
    """GLM's raw output for a call closed before its first <arg_key>: the server parses it with {} arguments.

    "empty_args": complete pairs follow the early </tool_call>; "empty_args_cut": the last
    <arg_value> is never closed (the pairs are not complete).
    """

    pairs = "".join(f"<arg_key>{key}</arg_key>\n<arg_value>{glm_value(value)}</arg_value>\n"
                    for key, value in arguments.items())
    pairs = pairs.removeprefix("<arg_key>")

    if kind == "empty_args_cut":
        pairs = pairs[:pairs.rindex("</arg_value>")]

    return (f"<think>Thinking about it.</think>I will call {name} now.<tool_call>{name}\n</tool_call>"
            f"{pairs}</tool_call><|observation|>")


def logprobs_of(text: str) -> dict[str, Any]:
    """vLLM's chat logprobs for a generated text: tokens of 5 bytes (a character may be split), with bytes."""

    data = text.encode("utf-8")
    tokens = [data[n:n + 5] for n in range(0, len(data), 5)]
    return {"content": [{"token": piece.decode("utf-8", "replace"), "logprob": -0.1, "bytes": list(piece),
                         "top_logprobs": []} for piece in tokens]}


class FakeOpenAIServer:
    def __init__(
        self,
        models: dict[str, int | None] | None = None,
        reject_midconv_system: bool = False,
        thinking: str = "kwargs",
        tool_calls_as_text: bool = False,
        delay_s: float = 0.0,
        text_first: bool = False,
        reasoning_field: str = "reasoning",
        tokenize: bool = True,
        think_end: bool = True,
        budget_cut: str | None = None,
        continuation: str = "toolcall",
        glm_text: str | None = None,
    ) -> None:
        self.models = models if models is not None else {"Qwen/Qwen3.8-27B": 40960}
        self.reject_midconv_system = reject_midconv_system
        self.thinking = thinking  # kwargs, system_word, nano_content, effort, always, never, in_content
        self.tool_calls_as_text = tool_calls_as_text
        self.delay_s = delay_s
        # The physician's first answer is plain text (the runner then sends
        # runtime feedback, a mid-conversation system message).
        self.text_first = text_first
        # Where the thinking text goes in the message (vLLM: reasoning;
        # other versions: reasoning_content).
        self.reasoning_field = reasoning_field
        # POST /tokenize (vLLM's, at the server root): a word count.
        self.tokenize = tokenize
        # thinking "nano_content": whether </think> closes the reasoning.
        self.think_end = think_end
        self.budget_cut = budget_cut
        self.continuation = continuation
        # GLM-4.6V writing its tool call as text (no tool_calls): "box"
        # <|begin_of_box|> in place of <tool_call>; "early_close" also
        # </tool_call> in place of the first <arg_key>; "two" two calls in
        # one turn. With "_submit_only" added,
        # only submit_report comes as text (the other calls as tool_calls).
        # "empty_args" / "empty_args_cut": the call comes as tool_calls with {}
        # arguments (closed before its first <arg_key>), its pairs after the
        # early </tool_call> in the raw output (the logprobs, when asked for),
        # complete or cut (glm_early_close_raw).
        self.glm_text = glm_text
        # Chat prompts tokenized with messages, by the id that names them.
        self.chat_prompts: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.tokenized: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments: Any) -> None:  # quiet
                pass

            def _send(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/v1/models":
                    self._send(200, {"object": "list", "data": [
                        {"id": name, "object": "model", **({} if length is None else {"max_model_len": length})}
                        for name, length in server.models.items()]})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")

                if self.path.rstrip("/") == "/tokenize":
                    if "messages" in body:
                        with server._lock:
                            server.chat_prompts.append(body)
                            tokens = [CHAT_PROMPT_ID + len(server.chat_prompts) - 1] + [1] * (PROMPT_TOKENS - 1)

                        self._send(200, {"count": len(tokens), "tokens": tokens, "max_model_len": 65536})
                        return

                    with server._lock:
                        server.tokenized.append(body.get("prompt"))

                    if server.tokenize:
                        words = len(str(body.get("prompt", "")).split())
                        self._send(200, {"count": words, "tokens": [2] * words, "max_model_len": 65536})
                    else:
                        self._send(404, {"detail": "Not Found"})

                    return

                with server._lock:
                    server.requests.append({"path": self.path, "body": body,
                                            "authorization": self.headers.get("Authorization")})
                    server.in_flight += 1
                    server.max_in_flight = max(server.max_in_flight, server.in_flight)

                try:
                    if server.delay_s:
                        time.sleep(server.delay_s)

                    status, answer = server.answer(self.path, body)
                finally:
                    with server._lock:
                        server.in_flight -= 1

                self._send(status, answer)

        self.httpd = _Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def __enter__(self) -> "FakeOpenAIServer":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat_bodies(self, model: str | None = None, tools: bool | None = None) -> list[dict[str, Any]]:
        with self._lock:
            bodies = [item["body"] for item in self.requests if item["path"].rstrip("/") != "/v1/completions"]

        return [body for body in bodies
                if (model is None or body.get("model") == model) and (tools is None or ("tools" in body) == tools)]

    # --- answers -------------------------------------------------------------------

    def completions_bodies(self) -> list[dict[str, Any]]:
        with self._lock:
            return [item["body"] for item in self.requests if item["path"].rstrip("/") == "/v1/completions"]

    def tool_choice(self, messages: list[dict[str, Any]], tools: list[str]) -> tuple[str, dict[str, Any]]:
        if "get_time" in tools:
            return "get_time", {"timezone": "UTC"}

        if not any(m.get("role") == "tool" for m in messages):
            return "ask_patient", {"question": "How old are you?"}

        return "submit_report", report_arguments()

    def continue_text(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.continuation == "error":
            return 500, {"error": {"message": "continuation failed"}}

        prompt = body.get("prompt") or []
        chat = self.chat_prompts[prompt[0] - CHAT_PROMPT_ID]
        name, arguments = self.tool_choice(chat["messages"], [t["function"]["name"] for t in chat.get("tools") or []])
        finish = "stop"

        if self.continuation == "toolcall" and self.budget_cut == "in_toolcall":
            text = f"{json.dumps(arguments)}}}]</TOOLCALL>"
        elif self.continuation == "toolcall":
            text = f"Now the call.\n<TOOLCALL>{json.dumps([{'name': name, 'arguments': arguments}])}</TOOLCALL>\n"
        elif self.continuation == "bad_json":
            text = f"<TOOLCALL>[{{\"name\": \"{name}\", \"arguments\": {{</TOOLCALL>"
        elif self.continuation == "length":
            text, finish = "Still going", "length"
        else:
            text = "Just text, no call."

        return 200, {"id": "cmpl-fake", "object": "text_completion", "model": body.get("model"),
                     "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                     "usage": {"prompt_tokens": len(prompt), "completion_tokens": 7, "total_tokens": len(prompt) + 7}}

    def answer(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if path.rstrip("/") == "/v1/completions":
            return self.continue_text(body)

        if path.rstrip("/") != "/v1/chat/completions":
            return 404, {"error": {"message": "not found"}}

        model = body.get("model")

        if model not in self.models:
            return 404, {"error": {"message": f"The model `{model}` does not exist."}}

        messages = body.get("messages") or []

        if self.reject_midconv_system and any(m.get("role") == "system" for m in messages[1:]):
            return 400, {"error": {"message": "System role must be the first message."}}

        reasoning = self._reasoning(body)
        tools = [tool["function"]["name"] for tool in body.get("tools") or []]

        if not tools:
            return 200, self._completion(model, content="I am 73 years old.", reasoning=reasoning)

        if self.budget_cut is not None and self.thinking == "nano_content" and reasoning is not None:
            # Stopped at max_tokens: inside the thinking, or after </think> in the answer.
            if self.budget_cut == "in_toolcall":
                name, _ = self.tool_choice(messages, tools)
                content = f'Thinking about it, step by step.</think>\n<TOOLCALL>[{{"name": "{name}", "arguments": '
            else:
                content = ("Thinking about it, step by step" if self.budget_cut == "in_thinking"
                           else "Thinking about it, step by step.</think>I will call")
            answer = self._completion(model, content=content, finish="length")
            answer["usage"] = {"prompt_tokens": 100, "completion_tokens": body.get("max_tokens"),
                               "total_tokens": 100 + body.get("max_tokens")}
            return 200, answer

        if "get_time" in tools:
            name, arguments = "get_time", {"timezone": "UTC"}
        elif self.text_first and not any(m.get("role") == "assistant" for m in messages):
            return 200, self._completion(model, content="I will first ask about age.", reasoning=reasoning)
        elif not any(m.get("role") == "tool" for m in messages):
            name, arguments = "ask_patient", {"question": "How old are you?"}
        else:
            name, arguments = "submit_report", report_arguments()

        call_id = f"call_{len(messages)}"

        if self.glm_text is not None:
            kind = self.glm_text.removesuffix("_submit_only")

            if (kind == self.glm_text or name == "submit_report") and kind.startswith("empty_args"):
                call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}
                answer = self._completion(model, content=f"I will call {name} now.", tool_calls=[call],
                                          reasoning=reasoning, finish="tool_calls")

                if body.get("logprobs"):
                    answer["choices"][0]["logprobs"] = logprobs_of(glm_early_close_raw(name, arguments, kind))

                return 200, answer

            if kind == self.glm_text or name == "submit_report":
                return 200, self._completion(model, content=glm_call_text(kind, name, arguments), reasoning=reasoning)

        if self.tool_calls_as_text:
            text = f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call>"
            return 200, self._completion(model, content=text, reasoning=reasoning)

        call = {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        return 200, self._completion(model, tool_calls=[call], reasoning=reasoning, finish="tool_calls")

    def _reasoning(self, body: dict[str, Any]) -> str | None:
        if self.thinking == "always":
            return "Thinking about it."

        if self.thinking == "kwargs":
            enabled = (body.get("chat_template_kwargs") or {}).get("enable_thinking")
            return "Thinking about it." if enabled else None

        if self.thinking == "effort":
            # Inkling 2 Mini style: chat_template_kwargs reasoning_effort sets the
            # level (default high); enable_thinking is ignored; the lowest level
            # still reasons, briefly.
            level = (body.get("chat_template_kwargs") or {}).get("reasoning_effort", "high")
            return "Hm." if level == "none" else f"Thinking about it at {level}."

        if self.thinking in ("system_word", "nano_content"):
            # Nemotron Nano v2 style: on unless the system prompt says /no_think;
            # enable_thinking is ignored.
            messages = body.get("messages") or []
            system = messages[0].get("content") if messages and messages[0].get("role") == "system" else ""
            return None if "/no_think" in (system or "") else "Thinking about it."

        return None

    def _completion(self, model: str, content: str | None = None, tool_calls: list | None = None,
                    reasoning: str | None = None, finish: str = "stop") -> dict[str, Any]:
        if self.thinking == "in_content":
            content = f"<think>Thinking about it.</think>{content or ''}"
            reasoning = None

        if self.thinking == "nano_content" and reasoning is not None:
            # Nemotron Nano v2 without a reasoning parser: the template opens
            # the think block, so content has the reasoning, then </think>.
            close = "</think>" if self.think_end else " "
            content = f"Thinking about it, step by step.{close}{content or ''}"
            reasoning = None

        message: dict[str, Any] = {"role": "assistant", "content": content}

        if tool_calls is not None:
            message["tool_calls"] = tool_calls

        if reasoning is not None:
            message[self.reasoning_field] = reasoning

        return {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }
