"""Routing accuracy / macro-F1 / weighted-F1."""

from __future__ import annotations

from typing import Any

from sklearn.metrics import accuracy_score, f1_score


def score_routing(records: list[dict[str, Any]]) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    per_case: list[dict[str, Any]] = []
    for r in records:
        expected = r.get("expected_specialty")
        assigned = r.get("specialty")
        routing = r.get("routing") or {}
        parse_error = routing.get("mode") == "llm_error" or (
            bool(expected) and str(assigned) not in {"cardiology", "pulmonology"}
        )
        ok = None
        if expected:
            pred = str(assigned) if assigned else "unparsed"
            y_true.append(str(expected))
            y_pred.append(pred)
            ok = pred == str(expected)
        per_case.append(
            {
                "case_id": r.get("case_id"),
                "modality": r.get("modality"),
                "expected_specialty": expected,
                "predicted_specialty": assigned,
                "route_mode": r.get("route_mode"),
                "routing_reason": routing.get("reason"),
                "n_questions": int(routing.get("n_questions") or 0),
                "parse_error": parse_error,
                "routed_correctly": ok,
            }
        )

    if not y_true:
        return {
            "mode": "routing",
            "n_cases": len(records),
            "n_scored": 0,
            "accuracy": None,
            "macro_f1": None,
            "weighted_f1": None,
            "n_correct": 0,
            "n_parse_error": 0,
            "per_case": per_case,
        }

    labels = sorted(set(y_true) | set(y_pred))
    n_correct = int(sum(1 for t, p in zip(y_true, y_pred) if t == p))
    n_parse_error = sum(1 for c in per_case if c.get("parse_error"))
    return {
        "mode": "routing",
        "n_cases": len(records),
        "n_scored": len(y_true),
        "n_correct": n_correct,
        "n_parse_error": n_parse_error,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "labels": labels,
        "per_case": per_case,
    }
