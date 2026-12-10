"""Deterministic process evaluation for encounter tool traces.

The scorer uses workflow constraints rather than exact sequence matching:
``get_visit_context`` may precede the interview, but the physician must speak
to the patient before ordering imaging. Chart-tool order in the middle is
intentionally flexible.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

TRACE_SCORE_VERSION = "1.0"

MODALITY_TOOLS: dict[str, tuple[str, str]] = {
    "echo": ("order_echo", "read_echo"),
    "cxr": ("order_cxr", "read_cxr"),
    "ecg": ("order_ecg", "read_ecg"),
}
ORDER_TOOLS = {pair[0] for pair in MODALITY_TOOLS.values()}
READ_TOOLS = {pair[1] for pair in MODALITY_TOOLS.values()}
SUBMIT_TOOLS = {"submit_diagnosis"}
CHART_TOOLS = {
    "get_visit_context",
    "access_history",
    "get_procedures",
    "get_medications",
    "get_vitals",
    "request_labs",
}
REPEATABLE_TOOLS = {"ask_patient"}
BAD_STATUSES = {
    "already_called",
    "already_submitted",
    "error",
    "not_ordered",
    "tool_not_available",
}

COMPONENT_MAX = {
    "critical_workflow": 30.0,
    "evidence_acquisition": 25.0,
    "action_relevance": 15.0,
    "efficiency": 10.0,
    "interview_quality": 10.0,
}
PROCESS_MAX = sum(COMPONENT_MAX.values())  # Outcome is reported separately.


def _tool_name(entry: dict[str, Any]) -> str:
    return str(entry.get("tool") or "")


def _status(entry: dict[str, Any]) -> str:
    return str((entry.get("result") or {}).get("status") or "").lower()


def _first_index(names: list[str], candidates: set[str]) -> int | None:
    return next((i for i, name in enumerate(names) if name in candidates), None)


def _infer_modality(record: dict[str, Any], names: list[str]) -> str | None:
    modality = str(record.get("modality") or record.get("dataset_modality") or "").lower()
    if modality in MODALITY_TOOLS:
        return modality
    for candidate, pair in MODALITY_TOOLS.items():
        if pair[0] in names or pair[1] in names:
            return candidate
    return None


def _is_route_only(record: dict[str, Any]) -> bool:
    return bool(record.get("route_only")) or record.get("eval_mode") == "routing_only"


def score_trace_case(
    record: dict[str, Any],
    *,
    outcome_correct: bool | None = None,
) -> dict[str, Any]:
    """Score one ordered ``tool_log`` using the clinician-agreed workflow."""
    case_id = str(record.get("case_id") or "")
    trace = [t for t in (record.get("tool_log") or []) if isinstance(t, dict)]
    names = [_tool_name(t) for t in trace]
    modality = _infer_modality(record, names)

    if _is_route_only(record):
        return {
            "case_id": case_id,
            "modality": modality,
            "applicable": False,
            "reason": "route-only run has no specialist encounter trace",
            "tool_sequence": names,
            "n_tool_calls": len(trace),
            "outcome_correct": outcome_correct,
        }

    if not trace:
        constraints = {
            "patient_before_imaging": False,
            "correct_modality_ordered": False,
            "order_before_read": False,
            "read_before_submit": False,
            "submission_terminal": False,
        }
        return {
            "case_id": case_id,
            "modality": modality,
            "applicable": True,
            "trace_available": False,
            "trace_valid": False,
            "process_score": 0.0,
            "combined_trace_outcome_score": (
                10.0 if outcome_correct is True else 0.0
            ) if outcome_correct is not None else None,
            "component_points": {name: 0.0 for name in COMPONENT_MAX},
            "component_max": COMPONENT_MAX,
            "constraints": constraints,
            "n_tool_calls": 0,
            "tool_sequence": [],
            "n_patient_questions": 0,
            "n_distinct_patient_questions": 0,
            "wrong_modality_orders": [],
            "wrong_modality_reads": [],
            "n_duplicate_calls": 0,
            "n_invalid_actions": 0,
            "useful_call_ratio": 0.0,
            "outcome_correct": outcome_correct,
        }

    expected_order, expected_read = MODALITY_TOOLS.get(modality or "", ("", ""))
    first_patient = _first_index(names, {"ask_patient"})
    first_order = _first_index(names, ORDER_TOOLS)
    expected_order_i = _first_index(names, {expected_order}) if expected_order else None
    expected_read_i = _first_index(names, {expected_read}) if expected_read else None
    first_submit = _first_index(names, SUBMIT_TOOLS)

    patient_before_imaging = (
        first_patient is not None
        and first_order is not None
        and first_patient < first_order
    )
    correct_modality_ordered = bool(
        expected_order_i is not None
        and _status(trace[expected_order_i]) in {"", "ordered"}
    )
    order_before_read = (
        correct_modality_ordered
        and expected_read_i is not None
        and expected_order_i < expected_read_i
        and _status(trace[expected_read_i]) in {"", "read"}
    )
    read_before_submit = (
        expected_read_i is not None
        and first_submit is not None
        and expected_read_i < first_submit
    )
    submission_terminal = (
        first_submit is not None
        and first_submit == len(names) - 1
        and sum(name in SUBMIT_TOOLS for name in names) == 1
    )

    constraints = {
        "patient_before_imaging": patient_before_imaging,
        "correct_modality_ordered": correct_modality_ordered,
        "order_before_read": order_before_read,
        "read_before_submit": read_before_submit,
        "submission_terminal": submission_terminal,
    }
    critical = 6.0 * sum(constraints.values())
    trace_valid = all(constraints.values())

    submit_boundary = first_submit if first_submit is not None else len(trace)
    before_submit = trace[:submit_boundary]
    successful_read = order_before_read
    has_context = any(_tool_name(t) in CHART_TOOLS for t in before_submit)
    evidence = (
        (8.0 if first_patient is not None and first_patient < submit_boundary else 0.0)
        + (12.0 if successful_read else 0.0)
        + (5.0 if has_context else 0.0)
    )

    wrong_orders: list[str] = []
    wrong_reads: list[str] = []
    unavailable_wrong_orders = 0
    for entry in trace:
        name = _tool_name(entry)
        if name in ORDER_TOOLS and name != expected_order:
            wrong_orders.append(name)
            if _status(entry) in {"not_available", "tool_not_available"}:
                unavailable_wrong_orders += 1
        elif name in READ_TOOLS and name != expected_read:
            wrong_reads.append(name)
    invalid_actions = sum(_status(entry) in BAD_STATUSES for entry in trace)
    relevance_penalty = (
        5.0 * (len(wrong_orders) - unavailable_wrong_orders)
        + 2.0 * unavailable_wrong_orders
        + 5.0 * len(wrong_reads)
        + 1.0 * invalid_actions
    )
    relevance = max(0.0, COMPONENT_MAX["action_relevance"] - relevance_penalty)

    counts = Counter(names)
    duplicate_calls = sum(
        max(0, count - 1)
        for name, count in counts.items()
        if name and name not in REPEATABLE_TOOLS
    )
    excess_calls = max(0, len(trace) - 10)
    efficiency_penalty = min(10.0, float(excess_calls + 2 * duplicate_calls + invalid_actions))
    efficiency = COMPONENT_MAX["efficiency"] - efficiency_penalty

    questions = [
        str((entry.get("args") or {}).get("question") or "").strip().lower()
        for entry in trace
        if _tool_name(entry) == "ask_patient"
    ]
    questions = [q for q in questions if q]
    distinct_questions = len(set(questions))
    interview = 0.0
    if first_patient is not None:
        interview += 6.0
    if distinct_questions >= 2:
        interview += 4.0
    elif distinct_questions == 1:
        interview += 2.0

    components = {
        "critical_workflow": round(critical, 4),
        "evidence_acquisition": round(evidence, 4),
        "action_relevance": round(relevance, 4),
        "efficiency": round(efficiency, 4),
        "interview_quality": round(interview, 4),
    }
    process_points = sum(components.values())
    process_score = round(100.0 * process_points / PROCESS_MAX, 4)
    combined = (
        round(0.9 * process_score + (10.0 if outcome_correct else 0.0), 4)
        if outcome_correct is not None
        else None
    )
    useful_calls = sum(
        name in CHART_TOOLS
        or name == "ask_patient"
        or name in {expected_order, expected_read}
        or name in SUBMIT_TOOLS
        for name in names
    )

    return {
        "case_id": case_id,
        "modality": modality,
        "applicable": True,
        "trace_available": bool(trace),
        "trace_valid": trace_valid,
        "process_score": process_score,
        "combined_trace_outcome_score": combined,
        "component_points": components,
        "component_max": COMPONENT_MAX,
        "constraints": constraints,
        "n_tool_calls": len(trace),
        "tool_sequence": names,
        "n_patient_questions": len(questions),
        "n_distinct_patient_questions": distinct_questions,
        "wrong_modality_orders": wrong_orders,
        "wrong_modality_reads": wrong_reads,
        "n_duplicate_calls": duplicate_calls,
        "n_invalid_actions": invalid_actions,
        "useful_call_ratio": round(useful_calls / len(trace), 4) if trace else 0.0,
        "outcome_correct": outcome_correct,
    }


def score_traces(
    records: list[dict[str, Any]],
    *,
    outcomes: list[bool | None] | None = None,
) -> dict[str, Any]:
    """Aggregate deterministic trace metrics over encounter records."""
    if outcomes is not None and len(outcomes) != len(records):
        raise ValueError("outcomes must align one-to-one with records")
    per_case = [
        score_trace_case(
            record,
            outcome_correct=outcomes[i] if outcomes is not None else None,
        )
        for i, record in enumerate(records)
    ]
    applicable = [case for case in per_case if case.get("applicable")]
    with_trace = [case for case in applicable if case.get("trace_available")]

    def _mean(key: str, cases: list[dict[str, Any]] = applicable) -> float | None:
        values = [float(case[key]) for case in cases if case.get(key) is not None]
        return sum(values) / len(values) if values else None

    def _rate(constraint: str) -> float | None:
        if not applicable:
            return None
        return sum(
            bool((case.get("constraints") or {}).get(constraint))
            for case in applicable
        ) / len(applicable)

    y_true = [1] * len(applicable)
    y_pred = [int(bool(case.get("trace_valid"))) for case in applicable]
    validity_accuracy = float(accuracy_score(y_true, y_pred)) if y_true else None
    validity_macro_f1 = (
        float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        if y_true
        else None
    )
    validity_weighted_f1 = (
        float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        if y_true
        else None
    )

    outcome_cases = [
        case for case in applicable if case.get("outcome_correct") is not None
    ]
    matrix = {
        "correct_good_trace": 0,
        "correct_poor_trace": 0,
        "incorrect_good_trace": 0,
        "incorrect_poor_trace": 0,
    }
    for case in outcome_cases:
        good = bool(case.get("trace_valid")) and float(case["process_score"]) >= 70.0
        correct = bool(case.get("outcome_correct"))
        matrix[
            ("correct_" if correct else "incorrect_")
            + ("good_trace" if good else "poor_trace")
        ] += 1

    component_means = {
        name: (
            sum(float(case["component_points"][name]) for case in applicable)
            / len(applicable)
            if applicable
            else None
        )
        for name in COMPONENT_MAX
    }
    by_modality: dict[str, dict[str, Any]] = {}
    for modality in sorted({str(case.get("modality") or "unknown") for case in applicable}):
        cases = [
            case
            for case in applicable
            if str(case.get("modality") or "unknown") == modality
        ]
        by_modality[modality] = {
            "n_cases": len(cases),
            "n_with_trace": sum(bool(case.get("trace_available")) for case in cases),
            "n_valid_traces": sum(bool(case.get("trace_valid")) for case in cases),
            "validity_rate": (
                sum(bool(case.get("trace_valid")) for case in cases) / len(cases)
                if cases
                else None
            ),
            "mean_process_score": (
                sum(float(case["process_score"]) for case in cases) / len(cases)
                if cases
                else None
            ),
        }
    return {
        "mode": "trace",
        "trace_score_version": TRACE_SCORE_VERSION,
        "policy": {
            "visit_context_before_patient": "allowed",
            "patient_before_first_imaging_order": "required",
            "matching_order_before_read": "required",
            "matching_read_before_submit": "required",
            "submission_terminal": "required",
            "chart_tool_order": "flexible",
        },
        "n_cases": len(records),
        "n_applicable": len(applicable),
        "n_route_only_excluded": len(per_case) - len(applicable),
        "n_with_trace": len(with_trace),
        "n_valid_traces": sum(bool(case.get("trace_valid")) for case in applicable),
        "mean_process_score": _mean("process_score"),
        "mean_combined_trace_outcome_score": _mean(
            "combined_trace_outcome_score", outcome_cases
        ),
        "accuracy": validity_accuracy,
        "macro_f1": validity_macro_f1,
        "weighted_f1": validity_weighted_f1,
        "constraint_rates": {
            name: _rate(name)
            for name in (
                "patient_before_imaging",
                "correct_modality_ordered",
                "order_before_read",
                "read_before_submit",
                "submission_terminal",
            )
        },
        "component_mean_points": component_means,
        "component_max": COMPONENT_MAX,
        "by_modality": by_modality,
        "mean_tool_calls": _mean("n_tool_calls"),
        "mean_useful_call_ratio": _mean("useful_call_ratio"),
        "wrong_modality_order_case_rate": (
            sum(bool(case.get("wrong_modality_orders")) for case in applicable)
            / len(applicable)
            if applicable
            else None
        ),
        "premature_submission_rate": (
            1.0 - _rate("read_before_submit")
            if _rate("read_before_submit") is not None
            else None
        ),
        "redundant_call_rate": (
            sum(int(case.get("n_duplicate_calls") or 0) for case in applicable)
            / sum(int(case.get("n_tool_calls") or 0) for case in applicable)
            if sum(int(case.get("n_tool_calls") or 0) for case in applicable)
            else None
        ),
        "outcome_trace_matrix": matrix if outcome_cases else None,
        "good_trace_threshold": {
            "trace_valid": True,
            "minimum_process_score": 70.0,
        },
        "per_case": per_case,
    }
