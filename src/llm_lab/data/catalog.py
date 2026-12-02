"""Transactional staging, bounded input batches and approximate deduplication."""

import json
import logging
import random
import sqlite3
import struct
from collections import Counter
from contextlib import closing

import pyarrow.parquet as pq

from .acquisition import guard_storage
from .document import Rejected, digest, make_document

LOG = logging.getLogger(__name__)
COLUMNS = ["id", "url", "text"]


def stable_seed(seed, label):
    return int(digest(f"{seed}:{label}")[:16], 16)


def make_catalog(path):
    db = sqlite3.connect(path)
    db.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, content TEXT UNIQUE NOT NULL, language TEXT NOT NULL,
            size INTEGER NOT NULL, ordering TEXT NOT NULL, payload TEXT NOT NULL,
            sketch BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS fingerprints (
            language TEXT NOT NULL, key INTEGER NOT NULL, id TEXT NOT NULL,
            size INTEGER NOT NULL,
            PRIMARY KEY (language, key, size, id)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS split_order ON documents(language, ordering, id);
        CREATE TABLE IF NOT EXISTS progress (source TEXT PRIMARY KEY, state TEXT NOT NULL);
    """)
    return db


def similarity(left, right, size):
    common = set(left) & set(right)
    bottom = sorted(set(left) | set(right))[:size]
    return len(common.intersection(bottom)) / len(bottom)


def near_duplicate(db, document, keys, filters):
    if not keys:
        return False
    size = document["normalized_size_bytes"]
    ratio = filters["near_length_ratio"]
    placeholders = ",".join("?" for _ in keys)
    candidates = db.execute(
        f"""SELECT DISTINCT d.id, d.sketch FROM fingerprints f
            JOIN documents d ON d.id = f.id
            WHERE f.language=? AND f.key IN ({placeholders}) AND f.size BETWEEN ? AND ?""",
        (document["language"], *keys, size * ratio, size / ratio),
    )
    for _, value in candidates:
        candidate = tuple(word[0] for word in struct.iter_unpack("<I", value))
        if similarity(keys, candidate, filters["near_sketch_size"]) >= filters["near_similarity"]:
            return True
    return False


def remember(db, document, keys, seed, filters):
    identifier = document["document_id"]
    content = document["content_sha256"]
    if db.execute("SELECT 1 FROM documents WHERE content=?", (content,)).fetchone():
        raise Rejected("exact_duplicate")
    if db.execute("SELECT 1 FROM documents WHERE id=?", (identifier,)).fetchone():
        raise Rejected("source_id_conflict")
    if near_duplicate(db, document, keys, filters):
        raise Rejected("near_duplicate")
    encoded = json.dumps(document, ensure_ascii=False, separators=(",", ":"))
    packed = struct.pack("<" + "I" * len(keys), *keys)
    language = document["language"]
    size = document["normalized_size_bytes"]
    db.execute(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
        (identifier, content, language, size, digest(f"{seed}:{identifier}"), encoded, packed),
    )
    db.executemany(
        "INSERT INTO fingerprints VALUES (?, ?, ?, ?)",
        ((language, key, identifier, size) for key in keys),
    )


def acquire_batches(path, seed, label, batch_rows):
    parquet = pq.ParquetFile(path)
    groups = list(range(parquet.num_row_groups))
    random.Random(stable_seed(seed, label)).shuffle(groups)
    for group_index in groups:
        yield from parquet.iter_batches(
            row_groups=[group_index], batch_size=batch_rows, columns=COLUMNS, use_threads=False
        )


def empty_progress():
    return {
        "batches": 0,
        "raw_bytes": 0,
        "acquired": 0,
        "accepted": 0,
        "clean_bytes": 0,
        "rejected": {},
        "complete": False,
    }


def save_progress(db, label, stats):
    db.execute("INSERT OR REPLACE INTO progress VALUES (?, ?)", (label, json.dumps(stats)))


def process_shard(db, path, source, config, state, target, root):
    label = source["sha256"]
    row = db.execute("SELECT state FROM progress WHERE source=?", (label,)).fetchone()
    stats = json.loads(row[0]) if row else empty_progress()
    if stats["complete"]:
        return
    LOG.info("Processing %s after %d input batches", source["path"], stats["batches"])
    rejected = Counter(stats["rejected"])
    batches = acquire_batches(path, config["seed"], label, config["batch_rows"])
    for batch_index, batch in enumerate(batches):
        if batch_index < stats["batches"]:
            continue
        rows = batch.to_pylist()
        rows.sort(key=lambda row: stable_seed(config["seed"], str(row.get("id"))))
        with db:
            for row in rows:
                if stats["acquired"] >= config["max_documents_per_shard"]:
                    stats["complete"] = True
                    break
                stats["acquired"] += 1
                raw = row.get("text")
                if isinstance(raw, str):
                    stats["raw_bytes"] += len(raw.encode("utf-8", errors="replace"))
                try:
                    document, keys = make_document(row, source, config["filters"], state["started"])
                    if stats["clean_bytes"] + document["normalized_size_bytes"] > target:
                        raise Rejected("shard_quota")
                    remember(db, document, keys, config["seed"], config["filters"])
                except Rejected as error:
                    rejected[str(error)] += 1
                    continue
                stats["accepted"] += 1
                stats["clean_bytes"] += document["normalized_size_bytes"]
                if target - stats["clean_bytes"] < config["filters"]["min_bytes"]:
                    stats["complete"] = True
                    break
            stats["batches"] = batch_index + 1
            stats["rejected"] = dict(rejected)
            save_progress(db, label, stats)
        # SQLite commits one batch at a time. Guard with space for subsequent writes.
        guard_storage(
            root,
            config["storage_limit_bytes"],
            config["batch_rows"] * (config["filters"]["max_bytes"] + 4096),
        )
        if stats["batches"] % 50 == 0:
            LOG.info(
                "%s: %d processed, %d clean bytes",
                source["path"],
                stats["acquired"],
                stats["clean_bytes"],
            )
        if stats["complete"]:
            return
    stats["complete"] = True
    with db:
        save_progress(db, label, stats)


def dataset_totals(db):
    by_language = {
        lang: {"documents": count, "clean_bytes": size}
        for lang, count, size in db.execute(
            "SELECT language, COUNT(*), SUM(size) FROM documents GROUP BY language"
        )
    }
    details = {
        source: json.loads(data) for source, data in db.execute("SELECT source,state FROM progress")
    }
    return by_language, details


def rows_for_split(db, by_language, weights):
    """Assign whole documents by byte-space midpoint in seeded order within each language."""
    for language, totals in sorted(by_language.items()):
        train, validation, _ = weights
        cumulative = 0
        total = totals["clean_bytes"]
        cursor = db.execute(
            "SELECT size, payload FROM documents WHERE language=? ORDER BY ordering, id",
            (language,),
        )
        with closing(cursor):
            for size, payload in cursor:
                midpoint = (2 * cumulative + size) * 100
                cumulative += size
                if midpoint < 2 * total * train:
                    split = "train"
                elif midpoint < 2 * total * (train + validation):
                    split = "validation"
                else:
                    split = "test"
                yield split, json.loads(payload)
