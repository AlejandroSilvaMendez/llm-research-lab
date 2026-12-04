"""Fail-closed GPU telemetry guard for supervised experiments."""

import math
import os
import statistics
import time
from datetime import UTC, datetime

from .control import MIN_PLAUSIBLE_C, Thermal, resolve_telemetry


def thermal_reason(pointer_or_csv):
    csv = resolve_telemetry(pointer_or_csv)
    if csv is None:
        return "telemetry_unavailable"
    try:
        with csv.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 16384))
            tail = stream.read()
        lines = tail.rsplit(b"\n")
        fields = lines[-2].decode("ascii").strip().split(",")
        if len(fields) != 5 or not all(math.isfinite(float(value)) for value in fields[1:]):
            return "telemetry_unavailable"
    except (OSError, ValueError, IndexError):
        return "telemetry_unavailable"
    reason, _ = Thermal(csv, 80, True, 6).check()
    if reason:
        return reason
    samples = []
    for line in lines[:-1]:
        try:
            stamp, temperature, *_ = line.decode("ascii").split(",")
            moment = datetime.fromisoformat(stamp.rstrip("Z")[:26]).replace(tzinfo=UTC)
            value = float(temperature)
            if moment.timestamp() >= time.time() - 40 and math.isfinite(value):
                samples.append((moment.timestamp(), value))
        except (UnicodeError, ValueError):
            continue
    if not samples:
        return "telemetry_unavailable"
    end = samples[-1][0]
    recent = [(moment, value) for moment, value in samples if moment >= end - 32]
    if any(value >= 80 for _, value in recent):
        return "thermal_limit"
    if any(value < MIN_PLAUSIBLE_C for _, value in recent):
        return "telemetry_unavailable"
    if recent[-1][0] - recent[0][0] >= 30 and statistics.fmean(value for _, value in recent) >= 75:
        return "sustained_heat"
    return None
