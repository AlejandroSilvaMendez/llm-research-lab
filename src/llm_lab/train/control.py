"""Run directory, logs, status, stop and pause requests, signals and thermal input."""

import json
import math
import os
import signal
import time
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock, Timeout

STOP_REQUEST = "stop.request"
PAUSE_REQUEST = "pause.request"
# A powered GPU cannot read below this; WDDM reports 0 when the sensor is unavailable.
MIN_PLAUSIBLE_C = 5.0


def utc_now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def write_json_atomic(path, payload):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


class RunDirectory:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.checkpoints = self.path / "checkpoints"
        self.run_file = self.path / "run.json"
        self.status_file = self.path / "status.json"
        self.events_file = self.path / "events.jsonl"
        self.console = self.path / "console.log"

    def lock(self):
        return FileLock(self.path / "run.lock", timeout=0)

    def active(self):
        """True while a trainer process holds the run lock."""
        lock = self.lock()
        try:
            lock.acquire()
        except Timeout:
            return True
        lock.release()
        return False

    def event(self, kind, **details):
        record = {"utc": utc_now(), "event": kind, **details}
        with self.events_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
            stream.flush()
        print(json.dumps(record), flush=True)

    def status(self, state, **details):
        payload = {"state": state, "pid": os.getpid(), "updated_utc": utc_now(), **details}
        write_json_atomic(self.status_file, payload)

    def read_status(self):
        if not self.status_file.exists():
            return {"state": "not_started", "alive": False}
        payload = json.loads(self.status_file.read_text(encoding="utf-8"))
        payload["alive"] = self.active()
        if not payload["alive"] and payload["state"] in ("starting", "running", "paused"):
            payload["state"] = "dead_without_final_status"
        return payload

    def request(self, name):
        (self.path / name).write_text(utc_now() + "\n")

    def requested(self, name):
        return (self.path / name).exists()

    def clear(self, name):
        (self.path / name).unlink(missing_ok=True)


class StopSignals:
    """Turn termination signals into a flag that is honored at the next step boundary."""

    NAMES = ("SIGTERM", "SIGINT", "SIGHUP")

    def __init__(self):
        self.received = None
        self._previous = {}

    def _handle(self, number, _frame):
        self.received = signal.Signals(number).name

    def __enter__(self):
        for name in self.NAMES:
            number = getattr(signal, name)
            self._previous[number] = signal.signal(number, self._handle)
        return self

    def __exit__(self, *_error):
        for number, handler in self._previous.items():
            signal.signal(number, handler)


def resolve_telemetry(path):
    """Resolve a rotation pointer strictly inside its run directory."""
    if path is None:
        return None
    path = Path(path)
    if path.suffix != ".pointer":
        return path
    try:
        with path.open("r", encoding="ascii") as stream:
            target = Path(stream.read(513).strip())
        if target.is_absolute() or len(target.parts) != 2 or target.name != "gpu.csv":
            return None
        generation = target.parts[0]
        if not generation.startswith("sampler-") or not generation[8:].isdecimal():
            return None
        resolved = (path.parent / target).resolve()
        if not resolved.is_relative_to(path.parent.resolve()):
            return None
        return resolved
    except (OSError, UnicodeError, ValueError):
        return None


class Thermal:
    """Read GPU temperature from the CSV written by the Windows sampler."""

    def __init__(self, path, maximum_c, required, stale_s, clock=time.time):
        self.path = Path(path) if path else None
        self.maximum_c = maximum_c
        self.required = required
        self.stale_s = stale_s
        self.clock = clock

    def latest(self):
        """Newest complete sample, or None. Read errors count as missing telemetry."""
        path = resolve_telemetry(self.path)
        if path is None:
            return None
        try:
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 4096))
                lines = stream.read().decode("ascii", errors="replace").splitlines()
        except OSError:
            return None
        for line in reversed(lines):
            parts = line.split(",")
            if len(parts) != 5:
                continue
            try:
                # Windows emits seven fractional digits; microseconds are enough.
                stamp = parts[0].rstrip("Z")[:26]
                moment = datetime.fromisoformat(stamp).replace(tzinfo=UTC).timestamp()
                return {"age_s": self.clock() - moment, "gpu_c": float(parts[1])}
            except ValueError:
                continue
        return None

    def check(self):
        """Return (stop reason or None, latest fresh temperature or None).

        The newest sample decides. A non-finite value or one below MIN_PLAUSIBLE_C (the driver
        reports 0 when the sensor is unavailable) is not a valid reading: it counts as missing
        telemetry and never hides behind an older sample. Any finite reading at or above the
        limit stops, however implausible.
        """
        sample = self.latest()
        fresh = (
            sample is not None
            and -self.stale_s <= sample["age_s"] <= self.stale_s
            and math.isfinite(sample["gpu_c"])
            and sample["gpu_c"] >= MIN_PLAUSIBLE_C
        )
        if not fresh:
            return ("telemetry_unavailable" if self.required else None), None
        if sample["gpu_c"] >= self.maximum_c:
            return "thermal_limit", sample["gpu_c"]
        return None, sample["gpu_c"]
