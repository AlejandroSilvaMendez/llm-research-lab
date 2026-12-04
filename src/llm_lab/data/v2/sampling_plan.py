"""Deterministic selection of whole-document exposures for a frozen training inventory."""

import collections
import hashlib
import heapq
import hmac
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Document:
    key: str
    fragments: tuple[int, ...]
    tokens: int


def ordered_exposures(documents, target, seed, cell):
    """Emit complete passes and at most one deterministic subset."""
    if (
        target < 0
        or any(doc.tokens <= 0 or not doc.fragments for doc in documents)
        or len({doc.key for doc in documents}) != len(documents)
    ):
        raise ValueError("Invalid sampling input")
    available = sum(doc.tokens for doc in documents)
    if target > available * 4:
        raise ValueError("A document would need more than four exposures")
    remaining = target
    for epoch in range(4):
        if not remaining:
            break
        ordered = sorted(
            documents,
            key=lambda doc: (
                hmac.digest(seed, f"{cell}\0{epoch}\0{doc.key}".encode(), "sha256"),
                doc.key,
            ),
        )
        for doc in ordered:
            if doc.tokens <= remaining:
                yield doc
                remaining -= doc.tokens
        if remaining < available and epoch == target // available:
            break


def interleave(cells, targets, seed):
    """Interleave by fraction of each cell's target already emitted."""
    if set(cells) != set(targets):
        raise ValueError("Sampling cells differ from target cells")
    if any(type(target) is not int or target < 0 for target in targets.values()):
        raise ValueError("Invalid target cell budget")
    pending = []
    emitted = collections.Counter()
    for cell in sorted(cells):
        if targets[cell] > 0:
            queue = ordered_exposures(cells[cell], targets[cell], seed, cell)
            heapq.heappush(pending, (Fraction(0), cell, queue))
    while pending:
        _, cell, queue = heapq.heappop(pending)
        if (doc := next(queue, None)) is None:
            if (targets[cell] - emitted[cell]) * 1000 > targets[cell]:
                raise ValueError(f"Whole documents cannot reach the target of {cell} within 0.1%")
            continue
        emitted[cell] += doc.tokens
        yield cell, doc
        heapq.heappush(pending, (Fraction(emitted[cell], targets[cell]), cell, queue))


def write_index(path, cells, targets, seed):
    """Write the experimental fragment index atomically, returning its SHA and entry count."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    digest = hashlib.sha256()
    entries = 0
    try:
        with temporary.open("xb") as stream:
            for _cell, doc in interleave(cells, targets, seed):
                data = np.asarray(doc.fragments, dtype="<u8").tobytes()
                stream.write(data)
                digest.update(data)
                entries += len(doc.fragments)
            if not entries:
                raise ValueError("Empty sampling plan")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest.hexdigest(), entries
