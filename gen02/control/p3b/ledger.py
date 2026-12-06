"""GPU journal in the format the engine experiments already use (issue #14 gpu-ledger.json).

Each entry reserves seconds before the GPU is touched. An entry without "used" counts its whole
reservation, so an attempt that dies without closing is never lost. Nothing is retried here.
"""

import fcntl
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ISSUE_CAP_S = 36000.0  # issue #14: 10 GPU hours
PHASE_CAP_S = 16200.0  # P3b proposal: 4.5 GPU hours, needs the owner's authorization
PHASE = "P3b"


class BudgetError(RuntimeError):
    pass


def charged(entry):
    return entry["used"] if "used" in entry else entry["reserved"]


def totals(entries):
    return {
        "issue_s": round(sum(charged(e) for e in entries), 3),
        "phase_s": round(sum(charged(e) for e in entries if e.get("phase") == PHASE), 3),
        "open": [e for e in entries if "used" not in e],
    }


def remaining(entries):
    used = totals(entries)
    return min(ISSUE_CAP_S - used["issue_s"], PHASE_CAP_S - used["phase_s"])


@contextmanager
def journal(path):
    """Locked read-modify-write. The journal must already exist: it is never recreated empty."""
    path = Path(path)
    with open(path.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries = json.loads(path.read_text())
        yield entries
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("w") as stream:
            stream.write(json.dumps(entries, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def reserve(path, stage, seconds):
    with journal(path) as entries:
        if totals(entries)["open"]:
            raise BudgetError("an earlier attempt never closed; the owner must reconcile it")
        if not 0 < seconds <= remaining(entries):
            raise BudgetError(f"GPU budget exhausted: {remaining(entries):.0f} s left")
        entries.append({
            "stage": stage, "phase": PHASE, "reserved": seconds,
            "started_utc": datetime.now(UTC).isoformat(timespec="seconds"), "heartbeat": 0.0,
        })
        return len(entries) - 1


def heartbeat(path, index, seconds):
    with journal(path) as entries:
        entries[index]["heartbeat"] = round(seconds, 3)


def close(path, index, seconds):
    with journal(path) as entries:
        if "used" in entries[index]:
            raise BudgetError("entry already closed")
        entries[index]["used"] = round(seconds, 3)


def reconcile(path, index, seconds, evidence):
    """Owner-approved closing of an attempt that died. Never below its last heartbeat."""
    with journal(path) as entries:
        entry = entries[index]
        if "used" in entry:
            raise BudgetError("entry already closed")
        if not entry["heartbeat"] + 30 <= seconds <= entry["reserved"]:
            raise BudgetError("value must cover the last heartbeat plus 30 s, within the reservation")
        entry.update(used=round(seconds, 3), reconciled=evidence)
