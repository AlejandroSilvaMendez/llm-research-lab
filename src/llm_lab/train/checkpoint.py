"""Atomic, hashed checkpoints. Only load checkpoints produced locally by this engine."""

import json
import os
import shutil
from pathlib import Path

import torch

from .cache import sha256_file

FORMAT = 1
PREFIX = "step-"
COMPLETE = "COMPLETE"


class CheckpointError(RuntimeError):
    pass


def _sync(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def name_for(step):
    return f"{PREFIX}{step:09d}"


def verify(directory):
    """Return the manifest of a complete, intact checkpoint or raise CheckpointError."""
    directory = Path(directory)
    try:
        marker = (directory / COMPLETE).read_text().strip()
        if marker != sha256_file(directory / "manifest.json"):
            raise CheckpointError(f"{directory.name}: manifest checksum mismatch")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        state = directory / "state.pt"
        if (
            manifest["format"] != FORMAT
            or state.stat().st_size != manifest["state_bytes"]
            or sha256_file(state) != manifest["state_sha256"]
        ):
            raise CheckpointError(f"{directory.name}: state checksum mismatch")
    except (OSError, ValueError, KeyError) as error:
        raise CheckpointError(f"{directory.name}: incomplete or unreadable ({error})") from error
    return manifest


def listing(root):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.name.startswith(PREFIX))


def save(root, step, state, fingerprint, *, keep_last, provenance=None):
    """Write into a temporary directory, flush, verify and rename. Then apply retention.

    `fingerprint` decides compatibility on resume; `provenance` is informational only.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    final = root / name_for(step)
    if final.exists():
        verify(final)
        return final
    staging = root / f".tmp-{name_for(step)}-{os.getpid()}"
    staging.mkdir()
    try:
        torch.save(state, staging / "state.pt")
        manifest = {
            "format": FORMAT,
            "step": step,
            "state_bytes": (staging / "state.pt").stat().st_size,
            "state_sha256": sha256_file(staging / "state.pt"),
            "counters": state["counters"],
            "fingerprint": fingerprint,
            "provenance": provenance or {},
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / COMPLETE).write_text(sha256_file(staging / "manifest.json") + "\n")
        for name in ("state.pt", "manifest.json", COMPLETE):
            _sync(staging / name)
        _sync(staging)
        verify(staging)
        staging.rename(final)
        _sync(root)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    prune(root, keep_last)
    return final


def prune(root, keep_last):
    """Delete only older checkpoints that are surplus to `keep_last` verified ones."""
    valid = []
    for path in reversed(listing(root)):
        try:
            verify(path)
        except CheckpointError:
            continue
        valid.append(path)
    for path in valid[max(keep_last, 1) :]:
        shutil.rmtree(path)


def latest(root):
    """Newest intact checkpoint, plus the reasons any newer ones were rejected."""
    rejected = []
    for path in reversed(listing(root)):
        try:
            return path, verify(path), rejected
        except CheckpointError as error:
            rejected.append((path, str(error)))
    detail = "; ".join(reason for _, reason in rejected) or "none exist"
    raise CheckpointError(f"No valid checkpoint: {detail}")


def quarantine(path):
    """Move a rejected checkpoint aside without deleting it."""
    target = path.with_name(f".rejected-{path.name}")
    index = 0
    while target.exists():
        index += 1
        target = path.with_name(f".rejected-{path.name}-{index}")
    path.rename(target)
    return target


def mismatches(expected, stored, prefix=""):
    if isinstance(expected, dict) and isinstance(stored, dict):
        found = []
        for key in sorted(set(expected) | set(stored)):
            found += mismatches(expected.get(key), stored.get(key), f"{prefix}{key}.")
        return found
    return [] if expected == stored else [prefix.rstrip(".")]


def load(directory, fingerprint):
    """Validate compatibility from the manifest before deserializing any state."""
    manifest = verify(directory)
    different = mismatches(fingerprint, manifest["fingerprint"])
    if different:
        raise CheckpointError(f"Checkpoint is incompatible with this run: {', '.join(different)}")
    return torch.load(Path(directory) / "state.pt", map_location="cpu", weights_only=True)
