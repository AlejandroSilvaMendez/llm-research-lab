"""Exact overlap between splits and between generations and train, by hashed token windows.

Windows lie inside one document and contain no control token. They are compared with 64-bit
polynomial hashes; an accidental collision is possible in principle and negligible here.
"""

import hashlib

import numpy as np

from llm_lab.train.cache import RESERVED

from .reserved import LANGUAGES

BASE = np.uint64(1_000_003)


def windows(ids, width):
    """Yield (n, hashes of every n-window, validity) for n = 1 .. width, built incrementally."""
    values = np.asarray(ids).astype(np.uint64)
    content = np.asarray(ids) > RESERVED  # BOS and EOS delimit documents.
    hashes = values.copy()
    valid = content.copy()
    for n in range(1, width + 1):
        if n > 1:
            with np.errstate(over="ignore"):
                hashes = hashes[:-1] * BASE + values[n - 1 :]
            valid = valid[:-1] & content[n - 1 :]
        yield n, hashes, valid
        if len(hashes) <= 1:
            return


def window_set(ids, width):
    """(hashes, start positions) of the valid windows of one width."""
    for n, hashes, valid in windows(ids, width):
        if n == width:
            return hashes[valid], np.flatnonzero(valid)
    return np.empty(0, np.uint64), np.empty(0, np.int64)


def document_digests(docs_ids, offsets):
    return [
        hashlib.sha256(np.asarray(docs_ids[a:b]).tobytes()).digest()
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]


def split_overlap(train_ids, train_offsets, docs, width):
    """Share of a split's documents and windows that also occur exactly in train."""
    train_offsets = np.asarray(train_offsets).astype(np.int64)
    known = set(document_digests(train_ids, train_offsets))
    identical = np.array([d in known for d in document_digests(docs.ids, docs.offsets)])
    reference = np.unique(window_set(train_ids, width)[0])
    hashes, starts = window_set(docs.ids, width)
    seen = np.isin(hashes, reference)
    owner = np.searchsorted(docs.offsets, starts, side="right") - 1
    result = {}
    for name in ("global", *LANGUAGES):
        if name == "global":
            documents = np.ones(len(docs), bool)
        else:
            documents = docs.languages == LANGUAGES.index(name)
        selected = documents[owner]
        result[name] = {
            "documents": int(documents.sum()),
            "documents_identical_to_train": int(identical[documents].sum()),
            "windows": int(selected.sum()),
            "windows_seen_in_train": int(seen[selected].sum()),
            "share_seen": float(seen[selected].mean()) if selected.any() else 0.0,
            "documents_with_a_seen_window": int(len(np.unique(owner[selected & seen]))),
        }
    return {"window_tokens": width, **result}


def generation_matches(train_ids, train_offsets, sequences, *, report_width, limit=256):
    """For each generated sequence: longest run of tokens that occurs in train, and how many
    train documents contain its matching windows of `report_width` tokens.
    """
    train_offsets = np.asarray(train_offsets).astype(np.int64)
    own = [dict() for _ in sequences]
    for index, sequence in enumerate(sequences):
        widest = min(limit, len(sequence) or 1)
        for n, hashes, valid in windows(np.array(sequence, np.int64), widest):
            if len(sequence) and valid.any():
                own[index][n] = hashes[valid]
    results = [
        {"tokens": len(s), "longest_match": 0, "matched_windows": 0, "train_documents": 0}
        for s in sequences
    ]
    active = {i for i, s in enumerate(sequences) if s}
    width = max((len(s) for s in sequences), default=0)
    if not width:
        return results
    for n, hashes, valid in windows(train_ids, min(limit, width)):
        queries = [own[i][n] for i in active if n in own[i]]
        if not queries:
            break
        query = np.unique(np.concatenate(queries))
        position = np.minimum(np.searchsorted(query, hashes), len(query) - 1)
        hit = valid & (query[position] == hashes)
        found = np.unique(hashes[hit])
        for index in list(active):
            mine = own[index].get(n)
            if mine is None or not np.isin(mine, found).any():
                active.discard(index)
                continue
            results[index]["longest_match"] = n
            if n == report_width:
                matched = mine[np.isin(mine, found)]
                starts = np.flatnonzero(hit & np.isin(hashes, matched))
                owners = np.searchsorted(train_offsets, starts, side="right") - 1
                results[index]["matched_windows"] = len(matched)
                results[index]["train_documents"] = int(len(np.unique(owners)))
        if not active:
            break
    return results
