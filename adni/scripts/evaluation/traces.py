"""Section 5: what the paper reports from the traces, per run folder; counts only.

- evidence_coverage.all_required_retrieved: episodes in which every tool the
  process score's evidence component requires returned success before the
  report (Evid. %);
- patient_interview: episodes whose first patient question came before any
  data tool (Ask %) and distinct patient questions per episode (Q).

Also the per-call token helpers scripts/token_means.py uses. No text from a
trace is written.
"""

from __future__ import annotations

from typing import Any

from scripts.evaluation.case_view import availability
from scripts.evaluation.inputs import Context
from scripts.evaluation.process_score import evidence as evidence_component
from scripts.evaluation.runs import RunFolder
from scripts.evaluation.stats import share
from scripts.evaluation.trace_parse import ParsedEpisode


def _number(value: Any) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def call_reasoning_tokens(usage: dict[str, Any]) -> tuple[int | None, str | None]:
    """(reasoning tokens, source) of one call: reported, tokenizer, output_tokens_upper_bound, or (None, None).

    A count the server reported wins; else the estimate the runner recorded
    for reasoning kept in content (scripts.model_registry.ReasoningInContentBackend).
    """

    reported = usage.get("reasoning_tokens")

    if isinstance(reported, int) and not isinstance(reported, bool):
        return reported, "reported"

    estimate = usage.get("reasoning_tokens_estimate")

    if isinstance(estimate, int) and not isinstance(estimate, bool):
        return estimate, usage.get("reasoning_tokens_estimate_method") or "unknown"

    return None, None


def reasoning_count(usage: dict[str, Any]) -> int | float | None:
    """Reported reasoning tokens, else a tokenizer estimate; never an upper bound."""

    value, source = call_reasoning_tokens(usage)
    return _number(value) if source in ("reported", "tokenizer") else None


def evidence_coverage(context: Context, folder: RunFolder, records: list[dict[str, Any]], parsed: dict) -> dict[str, Any]:
    # The evidence component's required tools (case file under the run's settings).
    case_availability: dict[str, dict[str, bool]] = {}
    complete = 0

    for record in records:
        p = parsed[(record["case_id"], record["rep"])]

        if record["case_id"] not in case_availability:
            case_availability[record["case_id"]] = availability(context.cases[record["case_id"]], folder.settings)

        complete += not evidence_component(p, case_availability[record["case_id"]], context.config)["missing_required"]

    return {
        "all_required_retrieved": {
            "episodes": complete,
            "of": len(records),
            "share": share(complete, len(records)),
            "rule": "every tool the evidence component of the process score requires (a data type available in "
                    "the case file under the run's settings; config process_score.evidence.required_tools) "
                    "returned success before the report",
        },
    }


def episode_interview(parsed: ParsedEpisode, config: dict[str, Any]) -> dict[str, Any]:
    """ask_before_data and the number of distinct patient questions (config
    trace.patient_interview). Positions are the process score's
    (ParsedEpisode.order): a rejected multi-call turn is no call."""

    data_tools = set(config["process_score"]["data_tools"])
    order = parsed.order()
    ask = parsed.first_index("ask_patient")
    first_data = next((index for index, tool in enumerate(order) if tool in data_tools), None)
    return {
        "ask_before_data": ask is not None and (first_data is None or ask < first_data),
        "distinct_questions": len({(c.question or "").strip().lower() for c in parsed.calls if c.kind == "patient"}),
    }


def _interview_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    before_data = sum(r["ask_before_data"] for r in rows)
    questions = [r["distinct_questions"] for r in rows]
    return {
        "episodes": len(rows),
        "ask_before_data": {"count": before_data, "share": share(before_data, len(rows))},
        "distinct_questions_mean": round(sum(questions) / len(questions), 4) if questions else None,
    }


def patient_interview(config: dict[str, Any], records: list[dict[str, Any]], parsed: dict) -> dict[str, Any]:
    rows = [episode_interview(parsed[(r["case_id"], r["rep"])], config) for r in records]
    rules = config["trace"]["patient_interview"]
    return {
        "all": _interview_block(rows),
        "rules": {key: rules[key] for key in ("order", "ask_before_data", "distinct_questions")},
    }


def trace_evaluation(
    context: Context,
    folder: RunFolder,
    records: list[dict[str, Any]],
    parsed: dict,
) -> dict[str, Any]:
    return {
        "evidence_coverage": evidence_coverage(context, folder, records, parsed),
        "patient_interview": patient_interview(context.config, records, parsed),
    }
