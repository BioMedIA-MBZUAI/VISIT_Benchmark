"""Metric blocks used by the tool and agent sections.

Records are dicts with a "case_id" and the fields named by the caller.
A prediction of None means the source gave no answer (a tool without a
result, a rule without its test): left out and counted. "failed" and
"Uncertain" are answers that are never right.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from scripts.evaluation.stats import STATES, Bootstrap, confusion, mcnemar_exact, metrics, share


def scored_block(
    bootstrap: Bootstrap | None,
    records: Sequence[dict[str, Any]],
    gold: str,
    predicted: str,
    keys: Sequence[str] = ("accuracy",),
    states: tuple[str, ...] = STATES,
    extra_columns: Sequence[str] = (),
    confusion_matrix: bool = False,
    by_group: bool = False,
) -> dict[str, Any]:
    """The metrics named in keys (accuracy, macro_f1), with CIs when bootstrap
    is given, over records with a gold state; optionally the confusion matrix
    and the recall per gold group."""

    with_gold = [r for r in records if r.get(gold) in states]
    rows = [r for r in with_gold if r.get(predicted) is not None]
    pairs = [(r[gold], r[predicted]) for r in rows]
    values = metrics(pairs, states)
    block: dict[str, Any] = {
        "evaluated": values["evaluated"],
        **{key: values[key] for key in keys},
        "no_gold": len(records) - len(with_gold),
        "no_prediction": len(with_gold) - len(rows),
    }

    if bootstrap is not None and rows:
        intervals = bootstrap.interval(
            rows, lambda sample: metrics([(r[gold], r[predicted]) for r in sample], states), keys
        )
        block["ci"] = {key: [value["ci_low"], value["ci_high"]] for key, value in intervals.items()}

    if confusion_matrix:
        columns = [*states, *(c for c in extra_columns if c not in states)]
        block["confusion_matrix"] = confusion(pairs, states, columns)

    if by_group:
        block["by_group"] = {
            state: {"cases": sum(g == state for g, _ in pairs), "correct": sum(g == state == p for g, p in pairs)}
            for state in states
            if any(g == state for g, _ in pairs)
        }

    return block


def progression_block(bootstrap: Bootstrap | None, records: Sequence[dict[str, Any]], month: int,
                      predicted: str, keys: Sequence[str] = ("accuracy", "macro_f1")) -> dict[str, Any]:
    """The prediction at month 24 or 36 against the gold diagnosis then, over
    all index cases."""

    return {"all": scored_block(bootstrap, records, f"dx_{month}", predicted, keys)}


def _conversion_counts(rows: Sequence[dict[str, Any]], predicted: str, converted_state: str) -> dict[str, Any]:
    converters = [r for r in rows if r["converted"] is True]
    stable = [r for r in rows if r["converted"] is False]
    detected = sum(r[predicted] == converted_state for r in converters)
    # A stable case is right only with a committed state other than the converted one.
    kept = sum(r[predicted] in STATES and r[predicted] != converted_state for r in stable)
    return {
        "converters": len(converters),
        "stable": len(stable),
        "true_positive": detected,
        "true_negative": kept,
        "sensitivity": share(detected, len(converters)),
        "specificity": share(kept, len(stable)),
    }


def mci_conversion(
    bootstrap: Bootstrap | None,
    records: Sequence[dict[str, Any]],
    predicted: str,
    rule: dict[str, Any],
) -> dict[str, Any]:
    """Sensitivity and specificity for conversion at 24 months, on MCI index
    cases with converted_24m known. failed and Uncertain are wrong."""

    index_rows = [r for r in records if r.get("gold_state") == rule["index_state"] and r.get("converted") is not None]
    rows = [r for r in index_rows if r.get(predicted) is not None]
    state = rule["predicted_conversion"]

    def block(subset: list[dict[str, Any]]) -> dict[str, Any]:
        counts = _conversion_counts(subset, predicted, state)

        if bootstrap is not None and subset:
            intervals = bootstrap.interval(
                subset, lambda sample: _conversion_counts(sample, predicted, state), ("sensitivity", "specificity")
            )
            counts["ci"] = {key: [value["ci_low"], value["ci_high"]] for key, value in intervals.items()}

        return counts

    return {"no_prediction": len(index_rows) - len(rows), "primary": block(rows)}


def paired(
    records: Sequence[dict[str, Any]],
    gold: str,
    first: str,
    second: str,
    states: tuple[str, ...] = STATES,
) -> dict[str, Any]:
    """2x2 of right/wrong for two answers on records where both have one
    and gold is one of states; exact McNemar on the discordant cells."""

    rows = [r for r in records if r.get(gold) in states and r.get(first) is not None and r.get(second) is not None]
    cells = Counter()

    for r in rows:
        a, b = r[first] == r[gold], r[second] == r[gold]

        if a and b:
            cells["both_right"] += 1
        elif a:
            cells["first_right_second_wrong"] += 1
        elif b:
            cells["first_wrong_second_right"] += 1
        elif r[first] == r[second]:
            cells["both_wrong_same_answer"] += 1
        else:
            cells["both_wrong_different_answer"] += 1

    names = ("both_right", "first_right_second_wrong", "first_wrong_second_right",
             "both_wrong_same_answer", "both_wrong_different_answer")
    return {
        "pairs": len(rows),
        **{name: cells[name] for name in names},
        "agreement": share(sum(r[first] == r[second] for r in rows), len(rows)),
        "mcnemar": mcnemar_exact(cells["first_right_second_wrong"], cells["first_wrong_second_right"]),
    }
