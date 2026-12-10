"""Small statistics helpers: bootstrap intervals, paired comparison, agreement."""

from __future__ import annotations

from typing import Sequence

import numpy as np

N_BOOTSTRAP = 10_000
SEED = 0


def _clean(values: Sequence[float | None]) -> np.ndarray:
    return np.array([v for v in values if v is not None and not np.isnan(v)], dtype=float)


def bootstrap_ci(
    values: Sequence[float | None], *, statistic=np.mean, confidence: float = 0.95
) -> dict[str, float | int | None]:
    """Mean (or other statistic) with a percentile bootstrap interval over cases."""
    data = _clean(values)
    if data.size == 0:
        return {"n": 0, "value": None, "low": None, "high": None}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, data.size, size=(N_BOOTSTRAP, data.size))
    stats = statistic(data[draws], axis=1)
    alpha = (1.0 - confidence) / 2.0
    return {
        "n": int(data.size),
        "value": float(statistic(data)),
        "low": float(np.quantile(stats, alpha)),
        "high": float(np.quantile(stats, 1.0 - alpha)),
    }


def paired_bootstrap_difference(
    a: Sequence[float | None], b: Sequence[float | None], *, confidence: float = 0.95
) -> dict[str, float | int | None]:
    """Mean of (a - b) over cases where both values exist, with a bootstrap interval."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    return bootstrap_ci([x - y for x, y in pairs], confidence=confidence)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Cohen's kappa for two raters over the same items (None if undefined)."""
    if len(a) != len(b) or not a:
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    if expected == 1.0:
        return None
    return float((observed - expected) / (1.0 - expected))


def rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator
