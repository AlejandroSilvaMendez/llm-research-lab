"""Document fragments, reproducible epoch plans and right-padded batches.

A document of n stored tokens (BOS ... EOS) holds n - 1 transitions. Fragments of at most
`context` tokens start every `context - 1` positions, so consecutive fragments share exactly
one token and every transition is a target exactly once. One fragment per row.
"""

import hashlib
from pathlib import Path

import numpy as np

from .cache import PAD, SPLITS


class FragmentSet:
    def __init__(self, directory, split, context):
        if split not in SPLITS:
            raise ValueError("The test split is reserved")
        if context < 2:
            raise ValueError("context must hold at least one transition")
        directory = Path(directory)
        self.context = context
        self.ids = np.memmap(directory / f"{split}.ids.bin", dtype="<u2", mode="r")
        offsets = np.fromfile(directory / f"{split}.offsets.bin", dtype="<u8").astype(np.int64)
        lengths = np.diff(offsets)
        if offsets[0] != 0 or offsets[-1] != len(self.ids) or (lengths < 3).any():
            raise ValueError("Inconsistent document offsets")
        stride = context - 1
        per_document = -(-(lengths - 1) // stride)
        document = np.repeat(np.arange(len(lengths)), per_document)
        first = np.cumsum(per_document) - per_document
        within = (np.arange(per_document.sum()) - first[document]) * stride
        self.starts = offsets[document] + within
        self.lengths = np.minimum(context, lengths[document] - within).astype(np.int64)
        self.documents = len(lengths)
        self.transitions = int((lengths - 1).sum())
        if int((self.lengths - 1).sum()) != self.transitions or (self.lengths < 2).any():
            raise ValueError("Fragments do not cover every transition exactly once")

    def __len__(self):
        return len(self.starts)

    def row(self, index):
        start = self.starts[index]
        return self.ids[start : start + self.lengths[index]]

    def collate(self, indices, pad_multiple):
        longest = int(self.lengths[indices].max())
        width = min(self.context, -(-longest // pad_multiple) * pad_multiple)
        batch = np.full((len(indices), width), PAD, dtype=np.int64)
        for position, index in enumerate(indices):
            row = self.row(index)
            batch[position, : len(row)] = row
        return batch

    def targets(self, indices):
        return int((self.lengths[indices] - 1).sum())


def epoch_plan(lengths, batch_size, seed, epoch, pool_batches):
    """Batches of fragment indices for one epoch. Nothing is dropped or repeated.

    The final batch may be smaller. With pooling, fragments are shuffled, grouped into pools,
    sorted by length inside each pool to reduce padding, and the batch order is reshuffled.
    """
    generator = np.random.Generator(np.random.PCG64([seed, epoch]))
    order = generator.permutation(len(lengths))
    if not pool_batches:
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    plan = []
    pool = pool_batches * batch_size
    for begin in range(0, len(order), pool):
        chunk = order[begin : begin + pool]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches = [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
        plan.extend(batches[i] for i in generator.permutation(len(batches)))
    return plan


def plan_digest(plan):
    state = hashlib.sha256()
    for batch in plan:
        state.update(np.asarray(batch, dtype="<i8").tobytes())
        state.update(b"|")
    return state.hexdigest()


class Sampler:
    """Explicit cursor over deterministic epoch plans."""

    def __init__(self, fragments, batch_size, seed, pool_batches, state=None):
        self.fragments = fragments
        self.arguments = (batch_size, seed, pool_batches)
        self.epoch = 0
        self.cursor = 0
        self._build(0)
        if state is not None:
            self.epoch, self.cursor = state["epoch"], state["cursor"]
            self._build(self.epoch)
            if state["plan_sha256"] != self.digest or not 0 <= self.cursor <= len(self.plan):
                raise ValueError("Epoch plan differs from the one stored in the checkpoint")

    def _build(self, epoch):
        batch_size, seed, pool_batches = self.arguments
        self.plan = epoch_plan(self.fragments.lengths, batch_size, seed, epoch, pool_batches)
        self.digest = plan_digest(self.plan)

    def next(self):
        if self.cursor >= len(self.plan):
            self.epoch += 1
            self.cursor = 0
            self._build(self.epoch)
        batch = self.plan[self.cursor]
        self.cursor += 1
        return batch

    def state(self):
        return {"epoch": self.epoch, "cursor": self.cursor, "plan_sha256": self.digest}


def padding_statistics(fragments, plan, pad_multiple):
    positions = used = targets = 0
    for batch in plan:
        lengths = fragments.lengths[batch]
        width = min(fragments.context, -(-int(lengths.max()) // pad_multiple) * pad_multiple)
        positions += width * len(batch)
        used += int(lengths.sum())
        targets += int((lengths - 1).sum())
    return {
        "batches": len(plan),
        "padded_positions": positions,
        "input_tokens": used,
        "targets": targets,
        "padding_fraction": 1 - used / positions,
        "targets_per_position": targets / positions,
    }


def evaluation_plan(fragments, batch_size, seed, max_batches):
    """Fixed validation batches. A limited evaluation samples both languages, not a prefix."""
    plan = epoch_plan(fragments.lengths, batch_size, seed, 0, pool_batches=64)
    return plan if max_batches is None else plan[:max_batches]
