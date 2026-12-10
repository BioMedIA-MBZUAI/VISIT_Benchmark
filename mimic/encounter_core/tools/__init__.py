"""
Physician tool server for Option 2 encounters.

Tools read backend case bundles; the physician agent never receives oracle fields directly.
"""

from encounter_core.tools.context import EncounterState, ToolContext
from encounter_core.tools.loaders import load_backend_case, load_encounter, load_jsonl_index
from encounter_core.tools.registry import TOOL_NAMES, execute_tool, get_tool_schemas

__all__ = [
    "EncounterState",
    "ToolContext",
    "TOOL_NAMES",
    "execute_tool",
    "get_tool_schemas",
    "load_backend_case",
    "load_encounter",
    "load_jsonl_index",
]
