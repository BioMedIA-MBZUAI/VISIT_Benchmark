"""Classify hosted-API failures so a run can retry, skip a case, or stop.

A transient error (rate limit, overload, timeout) is retried with backoff. A
fatal error (no credit, bad key) will fail every remaining case the same way, so
the batch should stop instead of logging one error row per case.
"""

from __future__ import annotations

import random
import time
from typing import Any

# HTTP statuses worth retrying: timeouts, conflicts, rate limits, server faults,
# and Anthropic's 529 "overloaded".
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
FATAL_STATUSES = frozenset({401, 403})
FATAL_MARKERS = (
    "credit balance is too low",
    "insufficient_quota",
    "exceeded your current quota",
    "billing",
    "invalid x-api-key",
    "invalid api key",
    "incorrect api key",
    "authentication_error",
)
MAX_ATTEMPTS = 6
BASE_DELAY_SECONDS = 2.0
MAX_DELAY_SECONDS = 60.0


class FatalAPIError(RuntimeError):
    """The provider refused the request in a way a retry cannot fix."""


def status_of(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


def is_fatal_api_error(exc: BaseException) -> bool:
    """True for exhausted credit, a rejected key, or a permission failure."""
    if isinstance(exc, FatalAPIError):
        return True
    if status_of(exc) in FATAL_STATUSES:
        return True
    text = str(exc).lower()
    return any(marker in text for marker in FATAL_MARKERS)


def is_retryable(exc: BaseException, status: int | None = None) -> bool:
    if is_fatal_api_error(exc):
        return False
    status = status if status is not None else status_of(exc)
    if status is not None:
        return status in RETRY_STATUSES
    # No status: a dropped connection or a timeout.
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


def backoff_seconds(attempt: int, retry_after: Any = None) -> float:
    """Delay before retry number `attempt` (1-based). Honours Retry-After."""
    try:
        if retry_after is not None and float(retry_after) > 0:
            return min(float(retry_after), MAX_DELAY_SECONDS)
    except (TypeError, ValueError):
        pass
    delay = min(BASE_DELAY_SECONDS * (2 ** (attempt - 1)), MAX_DELAY_SECONDS)
    return delay * (0.75 + 0.5 * random.random())


def sleep(seconds: float) -> None:  # separate so tests can patch it
    time.sleep(seconds)
