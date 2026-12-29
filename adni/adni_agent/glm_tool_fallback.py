"""GLM tool-call repairs: wrong tags around a physician tool call; tags only, never content.

Only for a model whose config/models.json entry has tool_call_repair "glm"
(adni_agent/agents/physician.py); for every other model nothing here runs.

GLM-4.6V sometimes gets the tags of a tool call wrong:

1. text_arg_key: the call is written as text without the opening <tool_call>
   that vLLM's GLM parser needs (often with <|begin_of_box|> in its place):

       <|begin_of_box|>submit_report
       <arg_key>cognitive_state</arg_key>
       <arg_value>CN</arg_value>
       ...

   The server returns it as content, with no tool_calls.
2. text_early_close: the same, with </tool_call> where the first <arg_key>
   belongs ("submit_report\n</tool_call>cognitive_state</arg_key>...").
3. empty_arguments: the call opens with <tool_call>, but </tool_call>
   stands where the first <arg_key> belongs. The server's parser then ends
   the call there and returns it with {} arguments, though the pairs follow
   in the model's output.

The fallback of the MIMIC encounters (mimic/encounter_core/runner/llm_client.py
in this repository, its GLM path only) reads 1: the box tokens are removed, then each tool name followed by
<arg_key>/<arg_value> pairs is one call. 2 is read the same way once
"</tool_call>" between the name and the first key is put back as
"<arg_key>". 3 is applied to a server-parsed call with {} arguments to a
tool whose schema has required fields: the model's raw output for that
request (adni_agent/openai_backend.py raw_output: the generated tokens, special
tokens included) is read, and if that call's block, after its early
</tool_call>, holds only complete <arg_key>/<arg_value> pairs, the pairs
are its arguments; otherwise the call stays as the server returned it (and
fails validation).

A value is the model's text, stripped, except one starting with [ or {,
which is read as JSON when it parses (the template writes lists and
objects as JSON); a list that does not parse stays text. No value is
changed, and the calls are checked as the server's would be: the same
validation, the same rule for several calls in one turn. The history holds
what the server would have returned had the tags been right.

Each repair is recorded per call in the physician's model_response event
(tool_call_repairs: [{type, parsed, tool}], with tool null for a text that
gave no call), with the text it was read from in tool_call_repair_source.
Older runs recorded the text fallback as tool_call_fallback
{syntax, parsed, calls}; the counts below read both.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from typing import Any

from adni_agent.llm_backend import ModelResponse, ToolCall


# The expressions of mimic/encounter_core/runner/llm_client.py (_GLM_TOOL_RE, _GLM_ARG_RE).
GLM_TOOL_RE = re.compile(
    r"(?P<name>[a-z_]+)\s*(?P<body>(?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)+)",
    re.DOTALL,
)
GLM_ARG_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
GLM_BOX_RE = re.compile(r"<\|begin_of_box\|>|<\|end_of_box\|>")
MARKER = "<arg_key>"

# A tool name, then </tool_call> where the first <arg_key> belongs: the key
# follows with its </arg_key> and no tag in between.
EARLY_CLOSE_RE = re.compile(r"(?P<name>[a-z_]+)[ \t]*\n?[ \t]*</tool_call>(?=[^<>]+</arg_key>)")
# Only complete pairs (the arguments of an early-closed call in the raw output).
PAIRS_RE = re.compile(r"\s*(?:<arg_key>[^<>]*</arg_key>\s*<arg_value>.*?</arg_value>\s*)+", re.DOTALL)
# A server-parsed call's block in the raw output: the name, then </tool_call> at once.
RAW_EARLY_CLOSE_RE = re.compile(r"\s*(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)\s*</tool_call>(?P<rest>.*)", re.DOTALL)
THINK_END = "</think>"
TOOL_CALL = "<tool_call>"
TOOL_CALL_END = "</tool_call>"

TEXT_ARG_KEY = "text_arg_key"
TEXT_EARLY_CLOSE = "text_early_close"
EMPTY_ARGUMENTS = "empty_arguments"
REPAIR_TYPES = (TEXT_ARG_KEY, TEXT_EARLY_CLOSE, EMPTY_ARGUMENTS)
# What older runs recorded (tool_call_fallback {"syntax": "glm_arg_key", ...}).
LEGACY_SYNTAX = "glm_arg_key"


@dataclass
class FallbackResult:
    """One attempt: the calls found (empty when nothing parsed), the text before the first,
    and per call whether its first <arg_key> had been written as </tool_call>."""

    calls: list[ToolCall]
    content_before: str | None
    early_closed: list[bool]
    tags_fixed: int = 0

    @property
    def parsed(self) -> bool:
        return bool(self.calls)


def glm_arg_value(raw: str) -> Any:
    """Arguments are plain text, except lists / objects, which the template writes as JSON."""

    text = raw.strip()

    if text[:1] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    return text


def glm_arguments(body: str) -> dict[str, Any]:
    return {key.strip(): glm_arg_value(value) for key, value in GLM_ARG_RE.findall(body)}


# --- 1 and 2: a call written as text ----------------------------------------------------------


def applies(response: ModelResponse) -> bool:
    """No tool_calls, and <arg_key> in the content or </tool_call> where the first one belongs."""

    content = response.content or ""
    return not response.tool_calls and bool(content) and (MARKER in content or bool(EARLY_CLOSE_RE.search(content)))


def put_back_first_arg_keys(text: str) -> tuple[str, list[int]]:
    """"name </tool_call>key</arg_key>" -> "name\\n<arg_key>key</arg_key>"; where each <arg_key> was put."""

    pieces, places, end = [], [], 0

    for match in EARLY_CLOSE_RE.finditer(text):
        pieces.append(text[end:match.start()] + match.group("name") + "\n")
        places.append(sum(len(p) for p in pieces))
        pieces.append("<arg_key>")
        end = match.end()

    pieces.append(text[end:])
    return "".join(pieces), places


def parse_glm_tool_calls(content: str, first_id: int = 0) -> FallbackResult:
    """The calls in a text, box tokens removed and first <arg_key> tags put back; ids fallback_<n>."""

    text, places = put_back_first_arg_keys(GLM_BOX_RE.sub("", content))
    calls, early = [], []
    first_start = None

    for number, match in enumerate(GLM_TOOL_RE.finditer(text)):
        if first_start is None:
            first_start = match.start()

        arguments = glm_arguments(match.group("body"))
        calls.append(ToolCall(
            name=match.group("name"),
            arguments=arguments,
            id=f"fallback_{first_id + number}",
            # The arguments string as llm_client.py writes it, as a server's would be.
            raw_arguments=json.dumps(arguments),
        ))
        early.append(any(match.start() <= place < match.end() for place in places))

    before = text[:first_start].strip() if first_start is not None else None
    return FallbackResult(calls=calls, content_before=before or None, early_closed=early, tags_fixed=len(places))


def apply(response: ModelResponse, first_id: int = 0) -> tuple[ModelResponse, list[dict[str, Any]], str | None]:
    """(the response to use, the per-call repair records, the text they were read from).

    Not applicable: (response, [], None). Not parsed: the response unchanged
    (a plain-text turn), one record with parsed false and tool
    null. Parsed: the calls, with the text before the first call as content.
    """

    if not applies(response):
        return response, [], None

    result = parse_glm_tool_calls(response.content or "", first_id)

    if not result.parsed:
        kind = TEXT_EARLY_CLOSE if result.tags_fixed else TEXT_ARG_KEY
        return response, [{"type": kind, "parsed": False, "tool": None}], response.content

    records = [{"type": TEXT_EARLY_CLOSE if early else TEXT_ARG_KEY, "parsed": True, "tool": call.name}
               for call, early in zip(result.calls, result.early_closed)]
    fixed = ModelResponse(content=result.content_before, tool_calls=result.calls, thinking=response.thinking)
    return fixed, records, response.content


# --- 3: a server-parsed call with {} arguments ----------------------------------------------------


def required_fields(tools: list[dict[str, Any]], name: str) -> list[str]:
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None

        if isinstance(function, dict) and function.get("name") == name:
            required = (function.get("parameters") or {}).get("required") or []
            return list(required) if isinstance(required, list) else []

    return []


def needs_arguments(call: ToolCall, tools: list[dict[str, Any]]) -> bool:
    """{} arguments (as the server parsed them) to a tool whose schema has required fields."""

    return call.arguments == {} and call.arguments_error is None and bool(required_fields(tools, call.name))


def raw_call_blocks(raw_output: str) -> list[str]:
    """The text after each <tool_call> in the answer part (after the last </think>)."""

    answer = raw_output.rsplit(THINK_END, 1)[-1]
    return answer.split(TOOL_CALL)[1:]


def arguments_after_early_close(block: str, name: str) -> tuple[dict[str, Any], str] | None:
    """The block of one call: "name</tool_call>key</arg_key><arg_value>v</arg_value>...</tool_call>".

    (the pairs, with the first <arg_key> put back; the block as the model
    wrote it, from <tool_call> to the call's last </tool_call>) when complete
    pairs and nothing else follow the early </tool_call>; else None.
    """

    match = RAW_EARLY_CLOSE_RE.match(block)

    if match is None or match.group("name") != name:
        return None

    written, close, _ = match.group("rest").partition(TOOL_CALL_END)
    rest = written.lstrip()

    if not rest or rest.startswith(MARKER):
        return None

    pairs = MARKER + rest

    if PAIRS_RE.fullmatch(pairs) is None:
        return None

    arguments = glm_arguments(pairs)
    source = TOOL_CALL + block[:match.start("rest")] + written + close
    return (arguments, source) if arguments else None


def repair_empty_arguments(
    response: ModelResponse,
    tools: list[dict[str, Any]],
    raw_output: str | None,
) -> tuple[ModelResponse, list[dict[str, Any]], str | None]:
    """(the response to use, the per-call repair records, the raw call blocks read).

    Only calls that need_arguments get a record; the others, and a response
    with none, are left as they came. A call whose block in the raw output
    does not give complete pairs (or with no raw output) stays as returned.
    """

    targets = [n for n, call in enumerate(response.tool_calls) if needs_arguments(call, tools)]

    if not targets:
        return response, [], None

    blocks = raw_call_blocks(raw_output) if raw_output else []
    # Block n is call n only when the server parsed each block as one call.
    usable = len(blocks) == len(response.tool_calls)
    calls, records, read = list(response.tool_calls), [], []

    for n in targets:
        call = calls[n]
        found = arguments_after_early_close(blocks[n], call.name) if usable else None

        if found is not None:
            arguments, source = found
            calls[n] = replace(call, arguments=arguments, raw_arguments=json.dumps(arguments), arguments_error=None)
            read.append(source)

        records.append({"type": EMPTY_ARGUMENTS, "parsed": found is not None, "tool": call.name})

    fixed = replace(response, tool_calls=calls) if read else response
    return fixed, records, "\n".join(read) if read else None


# --- counts, for the scorer ------------------------------------------------------------


def _physician_responses(events: list[Any]) -> list[dict[str, Any]]:
    return [
        event["content"]
        for event in events
        if isinstance(event, dict)
        and event.get("actor") == "physician"
        and event.get("action") == "model_response"
        and isinstance(event.get("content"), dict)
    ]


def repair_records(events: list[Any]) -> list[dict[str, Any]]:
    """Every per-call repair record of an episode; an older run's tool_call_fallback counts as text_arg_key."""

    records = []

    for content in _physician_responses(events):
        repairs = content.get("tool_call_repairs")

        if isinstance(repairs, list):
            records.extend(r for r in repairs if isinstance(r, dict) and r.get("type") in REPAIR_TYPES)

        legacy = content.get("tool_call_fallback")

        if isinstance(legacy, dict) and legacy.get("syntax") == LEGACY_SYNTAX:
            calls = legacy.get("calls") if isinstance(legacy.get("calls"), int) else 0

            if legacy.get("parsed") is True and calls:
                records.extend({"type": TEXT_ARG_KEY, "parsed": True} for _ in range(calls))
            else:
                records.append({"type": TEXT_ARG_KEY, "parsed": False})

    return records


def repair_counts(events: list[Any]) -> dict[str, dict[str, int]] | None:
    """{type: {parsed, not_parsed}} over the types that occurred; None when there is no repair."""

    records = repair_records(events)

    if not records:
        return None

    counts: dict[str, dict[str, int]] = {}

    for kind in REPAIR_TYPES:
        found = [r for r in records if r["type"] == kind]

        if found:
            parsed = sum(r.get("parsed") is True for r in found)
            counts[kind] = {"parsed": parsed, "not_parsed": len(found) - parsed}

    return counts


def merge_counts(many: list[dict[str, dict[str, int]] | None]) -> dict[str, dict[str, int]] | None:
    merged: dict[str, dict[str, int]] = {}

    for counts in many:
        for kind, numbers in (counts or {}).items():
            into = merged.setdefault(kind, {"parsed": 0, "not_parsed": 0})
            into["parsed"] += numbers["parsed"]
            into["not_parsed"] += numbers["not_parsed"]

    return {kind: merged[kind] for kind in REPAIR_TYPES if kind in merged} or None


def repair_text(counts: dict[str, dict[str, int]]) -> str:
    parts = [f"{kind} parsed {n['parsed']}, not parsed {n['not_parsed']}" for kind, n in counts.items()]
    return "GLM tool-call repairs (per call; tags only): " + "; ".join(parts)
