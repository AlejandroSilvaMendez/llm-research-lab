"""Fail-closed retry decision for a supervised run; it never launches a worker."""

import math

RECOVERABLE = frozenset({"telemetry_unavailable", "sustained_heat", "signal_15", "supervisor_lost"})
WINDOW = 6 * 60 * 60
MAX_WINDOW_ATTEMPTS = 3
MAX_RUN_ATTEMPTS = 12


def decide_retry(reason, attempts, now, *, telemetry_fresh, checkpoint_verified, remaining_s):
    if reason not in RECOVERABLE:
        return None, "terminal_stop_reason"
    if not math.isfinite(now) or not all(
        math.isfinite(value) and 0 <= value <= now for value in attempts
    ):
        return None, "invalid_retry_clock"
    if not checkpoint_verified:
        return None, "unverified_checkpoint"
    if not telemetry_fresh:
        return None, "stale_telemetry"
    if len(attempts) >= MAX_RUN_ATTEMPTS:
        return None, "run_retry_limit"
    recent = [value for value in attempts if now - value < WINDOW]
    if len(recent) >= MAX_WINDOW_ATTEMPTS:
        return None, "window_retry_limit"
    backoff = 30 * 2 ** len(recent)
    if not math.isfinite(remaining_s) or remaining_s <= backoff:
        return None, "budget_exhausted"
    return backoff, "recoverable"
