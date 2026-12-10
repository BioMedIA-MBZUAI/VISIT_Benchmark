"""Tool-call parser for NVIDIA Nemotron Nano v2 models on vLLM 0.31.

The model writes tool calls as  <TOOLCALL>[{"name": ..., "arguments": {...}}]</TOOLCALL>
(see its chat template). vLLM has no built-in parser for that format. This is NVIDIA's
own plugin (nemotron_toolcall_parser_no_streaming.py in the model repo) with the imports
moved to where vLLM 0.31 keeps them. Non-streaming requests only, like the original.

Used by serving/serve_vllm.sh:  --tool-parser-plugin <this file> --tool-call-parser nemotron_json
"""

import json
import re

from vllm.entrypoints.generate.base.protocol import (
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.logger import init_logger
from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager

logger = init_logger(__name__)

_START = "<TOOLCALL>"
# The closing tag is sometimes missing when the model stops right after the list.
_CALL_RE = re.compile(r"<TOOLCALL>(.*?)(?:</TOOLCALL>|$)", re.DOTALL)


class NemotronJSONToolParser(ToolParser):
    def extract_tool_calls(self, model_output, request):
        if _START not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        try:
            text = _CALL_RE.findall(model_output)[0].strip()
            if not text.startswith("["):
                text = "[" + text
            if not text.endswith("]"):
                text = text + "]"
            tool_calls = []
            for call in json.loads(text):
                args = call.get("arguments", {})
                tool_calls.append(
                    ToolCall(
                        type="function",
                        function=FunctionCall(
                            name=call["name"],
                            arguments=args if isinstance(args, str)
                            else json.dumps(args, ensure_ascii=False),
                        ),
                    )
                )
            content = model_output[: model_output.find(_START)].strip()
            return ExtractedToolCallInformation(
                tools_called=bool(tool_calls), tool_calls=tool_calls, content=content or None
            )
        except Exception:  # noqa: BLE001
            logger.exception("Could not read the tool call in: %s", model_output)
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def extract_tool_calls_streaming(self, *args, **kwargs):
        raise NotImplementedError("Tool calls are not supported in streaming mode.")


ToolParserManager.register_module("nemotron_json", module=NemotronJSONToolParser)
