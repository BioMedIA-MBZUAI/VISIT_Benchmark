"""Metrics shared by every section: classification metrics, quadratic
weighted kappa, the exact McNemar test, percentile bootstrap CIs over
cases, and descriptive summaries.

Pure Python: the repository's environment has no numpy or scipy.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any


STATES = ("CN", "MCI", "Dementia")


def round_or_none(value: float | None, places: int = 4) -> float | None:
    return None if value is None else round(value, places)


def metrics(pairs: Sequence[tuple[Any, Any]], states: tuple[str, ...] = STATES) -> dict[str, Any]:
    """Accuracy and macro-F1 over (gold, predicted) pairs.

    A prediction outside ``states`` ("Uncertain", "failed") is never right:
    recall is over every row of a gold class.
    """

    pairs = list(pairs)

    if not pairs:
        return {"evaluated": 0, "accuracy": None, "macro_f1": None}

    labels = [state for state in states if any(state in pair for pair in pairs)]
    f1s = []

    for state in labels:
        true_positive = sum(g == state and p == state for g, p in pairs)
        actual = sum(g == state for g, _ in pairs)
        predicted = sum(p == state for _, p in pairs)
        recall = true_positive / actual if actual else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    return {
        "evaluated": len(pairs),
        "accuracy": round(sum(g == p for g, p in pairs) / len(pairs), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
    }


def confusion(
    pairs: Iterable[tuple[Any, Any]],
    rows: Sequence[str],
    columns: Sequence[str],
) -> dict[str, dict[str, int]]:
    table = {gold: {predicted: 0 for predicted in columns} for gold in rows}

    for gold, predicted in pairs:
        if gold in table and predicted in table[gold]:
            table[gold][predicted] += 1

    return table


def quadratic_weighted_kappa(
    pairs: Sequence[tuple[str, str]],
    states: tuple[str, ...] = STATES,
) -> float | None:
    """Cohen's kappa with quadratic weights on ordered states; None when
    undefined (no pairs, or every pair in one class on both sides)."""

    pairs = [(g, p) for g, p in pairs if g in states and p in states]

    if not pairs:
        return None

    k = len(states)
    index = {state: n for n, state in enumerate(states)}
    observed = [[0.0] * k for _ in range(k)]

    for gold, predicted in pairs:
        observed[index[gold]][index[predicted]] += 1

    n = len(pairs)
    row = [sum(observed[i]) for i in range(k)]
    column = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    weight = [[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]
    seen = sum(weight[i][j] * observed[i][j] for i in range(k) for j in range(k))
    expected = sum(weight[i][j] * row[i] * column[j] / n for i in range(k) for j in range(k))

    if expected == 0:
        return None

    return 1 - seen / expected


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """Two-sided exact McNemar test on the discordant counts b and c."""

    n = b + c

    if n == 0:
        p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
        p = min(1.0, 2 * tail)

    return {"b": b, "c": c, "discordant": n, "p_value": round(p, 6)}


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear interpolation between order statistics (numpy's default)."""

    if not values:
        return None

    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = math.ceil(position)

    if low == high:
        return ordered[low]

    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def describe(values: Iterable[float | int | None]) -> dict[str, Any]:
    """n, median, IQR, mean, min and max of the values that are set."""

    values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]

    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None, "mean": None, "min": None, "max": None}

    return {
        "n": len(values),
        "median": round_or_none(percentile(values, 0.5)),
        "q1": round_or_none(percentile(values, 0.25)),
        "q3": round_or_none(percentile(values, 0.75)),
        "mean": round_or_none(sum(values) / len(values)),
        "min": min(values),
        "max": max(values),
    }


def share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


class Bootstrap:
    """Percentile CIs over cases, from one fixed seed.

    Records are dicts with a "case_id"; all records of a case are drawn
    together. The draws depend only on the seed and the number of cases, so
    every metric on the same case set uses the same resamples.
    """

    def __init__(self, seed: int, resamples: int, confidence: float = 0.95) -> None:
        self.seed = seed
        self.resamples = resamples
        self.confidence = confidence
        self._draws: dict[int, list[list[int]]] = {}

    def draws(self, n: int) -> list[list[int]]:
        if n not in self._draws:
            rng = random.Random(self.seed)
            self._draws[n] = [[rng.randrange(n) for _ in range(n)] for _ in range(self.resamples)]

        return self._draws[n]

    def interval(
        self,
        records: Sequence[dict[str, Any]],
        statistic: Callable[[list[dict[str, Any]]], dict[str, Any]],
        keys: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        """{key: {"value", "ci_low", "ci_high"}} for each key of statistic."""

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for record in records:
            grouped[record["case_id"]].append(record)

        clusters = [grouped[case] for case in sorted(grouped)]
        point = statistic(list(records))
        samples: dict[str, list[float]] = {key: [] for key in keys}

        if clusters:
            for draw in self.draws(len(clusters)):
                result = statistic([record for i in draw for record in clusters[i]])

                for key in keys:
                    value = result.get(key)

                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        samples[key].append(value)

        alpha = (1 - self.confidence) / 2
        return {
            key: {
                "value": point.get(key),
                "ci_low": round_or_none(percentile(samples[key], alpha)),
                "ci_high": round_or_none(percentile(samples[key], 1 - alpha)),
            }
            for key in keys
        }
