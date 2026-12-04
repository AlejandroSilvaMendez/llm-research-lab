"""Persistent catalog, exclusion index, group deduplication and sealed dataset snapshots."""

import collections
import hashlib
import json
import os
import re
import shutil
import sqlite3
import struct
import urllib.parse
import zlib
from itertools import batched
from pathlib import Path

import pyarrow.parquet as pq

from .g11_extract import MODEL_DISCLOSURE, RIGHTS_ALERT, clean, language_guess, pii_flags
from .g11_measure import sha_file
from .g11_transfer import digest, save_json

MASK = 2**64 - 1
WORDS = re.compile(r"[^\W_]+")
BENCHMARK = re.compile(
    r"(?i)\b(?:XQuAD|Belebele|MultiBLiMP|UniMorph|Universal Dependencies|"
    r"SQuAD|FLORES[- ]?200|preguntas PISA|PISA test items)\b"
)
PERM = tuple(
    (int.from_bytes(b[:8], "big") | 1, int.from_bytes(b[8:], "big"))
    for b in (
        hashlib.blake2b(f"dataset2/minhash/1/{i}".encode(), digest_size=16).digest()
        for i in range(128)
    )
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, state TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS excluded(key TEXT PRIMARY KEY) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS rejects(source TEXT, reason TEXT, n INTEGER NOT NULL,
                                  PRIMARY KEY(source,reason));
CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL UNIQUE,
    group_id TEXT NOT NULL, source TEXT NOT NULL, language TEXT NOT NULL, domain TEXT NOT NULL,
    author TEXT, region TEXT, era TEXT, journal TEXT, info TEXT NOT NULL, shingles BLOB NOT NULL,
    bytes INTEGER NOT NULL, content_hash TEXT NOT NULL, split TEXT, tokens INTEGER);
CREATE TABLE IF NOT EXISTS groups(id TEXT PRIMARY KEY, parent TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS aliases(key TEXT PRIMARY KEY, group_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS bands(band TEXT, document_id TEXT, PRIMARY KEY(band,document_id));
CREATE INDEX IF NOT EXISTS by_group ON documents(group_id);
"""


def canonical(url, *, legacy=False):
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return ""
    host = parsed.hostname.lower().removeprefix("www.")
    bits = host.split(".")
    if len(bits) >= 4 and bits[1] == "m" and host.endswith(".wikipedia.org"):
        host = ".".join((bits[0], *bits[2:]))
    path = urllib.parse.unquote(parsed.path).strip("/").replace(" ", "_")
    if host.endswith("wikipedia.org") or host.endswith(("wikibooks.org", "wikisource.org")):
        path = path.casefold()
    origin = host + "/" + path
    if legacy:
        return origin
    # A DOI, page or law identifier distinguishes records on shared endpoint paths.
    identifiers = urllib.parse.parse_qs(parsed.query)
    for label in ("pid", "id", "pageid", "curid", "oldid", "title"):
        if values := identifiers.get(label):
            return origin + "?" + label + "=" + values[0].strip().casefold()
    return origin


def works_key(author, title):
    return "work:" + " ".join(WORDS.findall(f"{author} {title}".casefold()))


def token_words(text):
    return WORDS.findall(text.casefold())


def word_shingles(words):
    return {
        int.from_bytes(hashlib.blake2b(x.encode(), digest_size=8).digest(), "big")
        for x in (" ".join(words[i : i + 5]) for i in range(len(words) - 4))
    }


def minhash(values):
    return tuple(min(((a * x + b) & MASK) for x in values) for a, b in PERM)


def bands(values):
    return [
        digest(struct.pack(">B4Q", index, *chunk))[:32]
        for index, chunk in enumerate(batched(values, 4))
    ]


def jaccard(left, right):
    union = len(left) + len(right) - len(left & right)
    return len(left & right) / union if union else 0.0


def pack(values):
    return zlib.compress(struct.pack(f">{len(values)}Q", *sorted(values)))


def unpack(data):
    return {x[0] for x in struct.iter_unpack(">Q", zlib.decompress(data))}


def split_for(group, seed):
    bucket = int(digest((seed + "|" + group).encode())[:16], 16) % 100
    return "train" if bucket < 96 else "validation" if bucket < 98 else "blind"


def private_file(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    sync_directory(path.parent)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def frozen_exclusions(catalog, repo):
    if catalog.meta("old_index") is not None:
        return
    config = json.loads((repo / "configs/data/gen00.json").read_text())
    evidence = []
    for shard in config["sources"][0]["shards"]:
        sha = shard["sha256"]
        path = repo / "datasets/data-engine/cache" / (sha + ".parquet")
        if sha_file(path) != sha:
            raise ValueError("GEN-00 raw origin checksum mismatch")
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=8192, columns=["id", "url"]):
            ids, urls = (column.to_pylist() for column in batch.columns)
            keys = []
            for identity, url in zip(ids, urls, strict=True):
                keys.append(("wiki-id:" + shard["language"] + ":" + str(identity),))
                if url and (normalized := canonical(url)):
                    keys.append((normalized,))
            catalog.db.executemany("INSERT OR IGNORE INTO excluded VALUES (?)", keys)
        evidence.append({"sha256": sha, "rows_metadata_only": parquet.metadata.num_rows})
    catalog.set_meta("old_index", evidence)
    catalog.db.commit()


class Catalog:
    def __init__(self, root):
        self.root = root
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.blobs = self.root / "blobs"
        self.blobs.mkdir(mode=0o700, exist_ok=True)
        self.sealed = self.root / "sealed-blobs"
        self.sealed.mkdir(mode=0o700, exist_ok=True)
        self.db = sqlite3.connect(root / "catalog.sqlite", timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)

    def meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))

    def reject(self, source, reason):
        self.db.execute(
            "INSERT INTO rejects VALUES (?,?,1) ON CONFLICT(source,reason) DO UPDATE SET n=n+1",
            (source, reason),
        )

    def find(self, identity):
        while (
            entry := self.db.execute("SELECT parent FROM groups WHERE id=?", (identity,)).fetchone()
        ) and entry[0] != identity:
            identity = entry[0]
        return identity

    def merge(self, members):
        roots = sorted({self.find(group) for group in members})
        root = roots[0]
        self.db.executemany("UPDATE groups SET parent=? WHERE id=?", ((root, x) for x in roots[1:]))
        return root

    def group(self, aliases, linked):
        anchor = digest(min(aliases).encode())
        self.db.execute("INSERT OR IGNORE INTO groups VALUES (?,?)", (anchor, anchor))
        groups = [anchor, *linked]
        for alias in sorted(set(aliases)):
            existing = self.db.execute(
                "SELECT group_id FROM aliases WHERE key=?", (alias,)
            ).fetchone()
            if existing:
                groups.append(existing[0])
            else:
                self.db.execute("INSERT INTO aliases VALUES (?,?)", (alias, anchor))
        return self.merge(groups)

    def repair_query_aliases(self):
        if self.meta("query_alias_repair") is not None:
            return
        data = self.db.execute("SELECT id, info, split FROM documents ORDER BY id").fetchall()
        if not data:
            self.set_meta("query_alias_repair", {"checked_existing": 0, "updated": 0})
            return
        with self.db:
            self.db.execute("DELETE FROM groups")
            self.db.execute("DELETE FROM aliases")
            updates = 0
            for row in data:
                info = json.loads(row["info"])
                old_key = canonical(info["url"], legacy=True)
                new_key = canonical(info["url"])
                keys = info["aliases"]
                if old_key and old_key != new_key and old_key in keys:
                    keys = [new_key if key == old_key else key for key in keys]
                    updates += 1
                info["aliases"] = keys
                group = self.group(keys, [])
                self.db.execute(
                    "UPDATE documents SET group_id=?, info=? WHERE id=?",
                    (group, json.dumps(info, ensure_ascii=False), row["id"]),
                )
            self.set_meta(
                "query_alias_repair",
                {
                    "checked_existing": len(data),
                    "updated": updates,
                    "prior_splits_preserved_or_quarantined": True,
                },
            )

    def threshold_match(self, keys, values, threshold):
        marks = ",".join("?" for _ in keys)
        query = (
            f"SELECT DISTINCT d.id, d.group_id, d.shingles FROM bands b JOIN documents d "
            f"ON d.id=b.document_id WHERE b.band IN ({marks})"
        )
        for item in self.db.execute(query, keys):
            other = unpack(item["shingles"])
            if min(len(values), len(other)) < threshold * max(len(values), len(other)):
                continue
            if jaccard(values, other) >= threshold:
                yield item

    def validate_candidate(self, doc, policy):
        url = canonical(doc["url"])
        host = url.split("/", 1)[0]
        if not url and doc["source"] != "procedural":
            return "missing_origin"
        if any(host == x or host.endswith("." + x) for x in policy["blocked_hosts"]):
            return "whole_source_benchmark_quarantine"
        origin_keys = {*doc["aliases"], url}
        if any(
            self.db.execute("SELECT 1 FROM excluded WHERE key=?", (key,)).fetchone()
            for key in origin_keys
        ):
            return "legacy_origin"
        if doc["domain"] not in policy["quotas"].get(doc["language"], {}):
            return "unsupported_cell"
        if not all(doc.get(k) for k in ("license", "proof", "revision", "attribution", "aliases")):
            return "missing_rights_or_provenance"
        if BENCHMARK.search(doc["text"]) or BENCHMARK.search(doc["url"]):
            return "benchmark_reference"
        if MODEL_DISCLOSURE.search(doc["text"]) or RIGHTS_ALERT.search(doc["text"]):
            return "third_party_or_llm"
        return None

    def ingest(self, doc, policy):
        reason = self.validate_candidate(doc, policy)
        text = clean(doc["text"])
        words = token_words(text)
        data = text.encode()
        if not reason:
            if any(pii_flags(text).values()):
                reason = "possible_pii"
            elif doc["source"] != "procedural" and (
                not policy["min_document_bytes"] <= len(data) <= policy["max_document_bytes"]
                or len(words) < 65
                or sum(c.isalpha() for c in text) < len(text) * 0.48
            ):
                reason = "length_or_low_letter_ratio"
            elif doc["source"] != "procedural" and language_guess(text)[0] != doc["language"]:
                reason = "language"
            elif text.count("\ufffd") > 3 or len(re.findall(r"\w{44,}", text)) > 8:
                reason = "ocr_or_markup"
        if reason:
            self.reject(doc["source"], reason)
            return False
        fingerprint = digest(" ".join(words).encode())
        existing = self.db.execute(
            "SELECT group_id FROM documents WHERE fingerprint=?", (fingerprint,)
        ).fetchone()
        if existing:
            self.group(doc["aliases"], [existing[0]])
            self.reject(doc["source"], "exact_duplicate")
            return False
        values = word_shingles(words)
        keys = bands(minhash(values)) if values else []
        near = list(self.threshold_match(keys, values, policy["lsh"]["threshold"])) if keys else []
        group = self.group(doc["aliases"], [item["group_id"] for item in near])
        if near:
            self.reject(doc["source"], "near_duplicate")
            return False
        identity = digest((doc["source"] + "\n" + fingerprint).encode())
        private_file(self.blobs / identity, data)
        info = {key: value for key, value in doc.items() if key != "text"}
        self.db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                identity,
                fingerprint,
                group,
                doc["source"],
                doc["language"],
                doc["domain"],
                doc.get("author"),
                doc.get("region"),
                doc.get("era"),
                doc.get("journal"),
                json.dumps(info, ensure_ascii=False),
                pack(values),
                len(data),
                digest(data),
                None,
                None,
            ),
        )
        self.db.executemany("INSERT INTO bands VALUES (?,?)", ((key, identity) for key in keys))
        return True

    def split_groups(self, policy, tokenizer):
        groups = collections.defaultdict(list)
        for row in self.db.execute("SELECT id,group_id,split,tokens FROM documents ORDER BY id"):
            groups[self.find(row["group_id"])].append(row)
        for group, rows in sorted(groups.items()):
            prior = {r["split"] for r in rows if r["split"]}
            if len(prior) > 1 or "quarantined" in prior:
                split = "quarantined"
            else:
                split = next(iter(prior)) if prior else split_for(group, policy["seed"])
            for row in rows:
                count = row["tokens"] if split == "train" and row["split"] == "train" else None
                if split == "train" and count is None:
                    text = (self.blobs / row["id"]).read_text(encoding="utf-8")
                    count = len(tokenizer.encode(text, add_special_tokens=False).ids)
                if (group, split, count) == (row["group_id"], row["split"], row["tokens"]):
                    continue
                self.db.execute(
                    "UPDATE documents SET group_id=?, split=?, tokens=? WHERE id=?",
                    (group, split, count, row["id"]),
                )
        self.db.commit()

    def counts(self, policy, stage):
        observed = collections.Counter()
        by_source = collections.Counter()
        by_author = collections.Counter()
        by_group = collections.Counter()
        by_journal = collections.Counter()
        by_language = collections.Counter()
        groups = collections.defaultdict(set)
        licenses = collections.Counter()
        held = collections.defaultdict(collections.Counter)
        procedural = collections.Counter()
        region_counts = collections.Counter()
        era_counts = collections.Counter()
        journal_counts = collections.Counter()
        by_split_cell = collections.Counter()
        for row in self.db.execute(
            "SELECT split,language,domain,bytes,tokens,group_id,source,info,"
            "author,region,era,journal "
            "FROM documents WHERE split IS NOT NULL"
        ):
            split = row["split"]
            held[split]["documents"] += 1
            held[split]["clean_bytes"] += row["bytes"]
            by_split_cell[split, row["language"], row["domain"]] += 1
            if split != "train":
                continue
            n = row["tokens"]
            lang, domain = row["language"], row["domain"]
            cell = lang, domain
            if row["region"] and row["region"] not in {"project", "multiregional"}:
                region_counts[lang, row["region"]] += n
            if row["era"]:
                era_counts[lang, row["era"][:3] + "0s"] += n
            if row["journal"]:
                journal_counts[lang, row["journal"]] += n
            observed[cell] += n
            groups[cell].add(row["group_id"])
            by_source[row["source"]] += n
            by_group[lang, row["group_id"]] += n
            by_author[lang, row["author"] or row["source"]] += n
            if row["journal"]:
                by_journal[lang, row["journal"]] += n
            by_language[lang] += n
            licenses[json.loads(row["info"])["license"]] += 1
            if row["source"] == "procedural":
                procedural[lang] += n
        total = by_language.total()
        d = policy["diversity"]
        percentage = stage["percent"]
        factor = policy["bpe_candidate_factor_floor"]
        floor = lambda n: n * factor["numerator"] // factor["denominator"]  # noqa: E731
        cells = []
        failures = []
        for lang, domains in policy["quotas"].items():
            for name, quota in domains.items():
                tokens = observed[lang, name]
                target = quota * percentage // 100
                n_groups = len(groups[lang, name])
                if floor(tokens) < target:
                    failures.append(f"quota:{lang}:{name}")
                if n_groups < d["min_groups_per_cell"]:
                    failures.append(f"groups:{lang}:{name}")
                cells.append(
                    {
                        "language": lang,
                        "domain": name,
                        "groups": n_groups,
                        "stage_target_candidate_tokens": target,
                        "train_bpe8192": tokens,
                        "train_candidate_low": floor(tokens),
                        "train_candidate_high": tokens,
                        "candidate_low_deficit": max(0, target - floor(tokens)),
                    }
                )
        if total:
            if max(by_source.values(), default=0) > total * d["source_max"]:
                failures.append("source_concentration")
            if (
                abs(by_language["en"] - by_language["es"])
                > total * d["max_language_difference_fraction"]
            ):
                failures.append("bilingual_parity")
        for lang in policy["quotas"]:
            whole = by_language[lang]
            if observed[lang, "encyclopedia"] > whole * d["encyclopedia_per_language_max"]:
                failures.append(f"encyclopedia_concentration:{lang}")
            for metric, data, denominator, limit in (
                ("work", by_group, whole, d["work_per_language_max"]),
                ("author", by_author, whole, d["author_per_language_max"]),
                (
                    "science_journal",
                    by_journal,
                    observed[lang, "science"],
                    d["science_journal_per_language_max"],
                ),
            ):
                if any(k[0] == lang and n > denominator * limit for k, n in data.items()):
                    failures.append(f"{metric}_concentration:{lang}")
            if sum(x[0] == lang for x in region_counts) < 2:
                failures.append(f"country_diversity:{lang}")
            if sum(x[0] == lang for x in era_counts) < 2:
                failures.append(f"decade_diversity:{lang}")
            if sum(x[0] == lang for x in journal_counts) < 2:
                failures.append(f"journal_diversity:{lang}")
            if procedural[lang] > d["procedural_max_per_language"]:
                failures.append(f"procedural_cap:{lang}")
        if not held["blind"]["documents"] or not held["validation"]["documents"]:
            failures.append("missing_holdout")
        group_split_counts = collections.Counter(
            row[0]
            for row in self.db.execute(
                "SELECT DISTINCT split,group_id FROM documents WHERE split IS NOT NULL"
            )
        )
        return {
            "percent": percentage,
            "cells": cells,
            "gate_failures": failures,
            "totals_bpe8192_train": dict(by_language),
            "train_candidate_total_range": [floor(total), total],
            "split_metadata": {k: dict(v) for k, v in held.items()},
            "train_by_source_bpe8192": dict(by_source),
            "train_license_document_counts": dict(licenses),
            "groups_per_split": dict(group_split_counts),
            "provenance_coverage_bpe8192": {
                name: {
                    lang: {item: n for (lang_id, item), n in data.items() if lang_id == lang}
                    for lang in policy["quotas"]
                }
                for name, data in (
                    ("explicit_regions", region_counts),
                    ("decades", era_counts),
                    ("journal_collections", journal_counts),
                )
            },
            "split_counts_by_cell": [
                {"split": split, "language": lang, "domain": domain, "documents": n}
                for (split, lang, domain), n in sorted(by_split_cell.items())
            ],
        }

    def snapshot(self, policy, verdict, layout, *, train_ids=None):
        files = []
        signatures = hashlib.sha256()
        rows = list(
            self.db.execute(
                "SELECT id,group_id,split,content_hash,bytes,info FROM documents "
                "WHERE split IN ('train','validation','blind') ORDER BY split,id"
            )
        )
        if train_ids is not None:
            rows = [row for row in rows if row["split"] != "train" or row["id"] in train_ids]
        for item in rows:
            signatures.update(
                (
                    item["split"]
                    + "|"
                    + item["group_id"]
                    + "|"
                    + item["id"]
                    + "|"
                    + item["content_hash"]
                    + "\n"
                ).encode()
            )
        logical = signatures.hexdigest()
        store = self.root / "snapshots"
        store.mkdir(mode=0o700, exist_ok=True)
        suffix = "candidate" if verdict == "target_met" else "partial"
        final = store / (suffix + "-" + logical[:16] + "-" + layout[:12])
        staging = store / (final.name + ".staging")
        if final.exists():
            self.verify_snapshot(final)
            return final.name
        staging.mkdir(exist_ok=True, mode=0o700)
        group_records = collections.defaultdict(set)
        provenance_lines = []
        for item in rows:
            rel = Path(item["split"]) / item["id"]
            directory = (staging / rel).parent
            directory.mkdir(mode=0o700, exist_ok=True)
            content = self.blobs / item["id"]
            sealed = self.sealed / item["id"]
            if item["split"] == "blind" and not sealed.exists():
                content.rename(sealed)
                sealed.chmod(0o400)
            if item["split"] == "blind":
                content = sealed
            if sha_file(content) != item["content_hash"]:
                raise ValueError("source blob integrity")
            target = staging / rel
            if target.exists():
                if sha_file(target) != item["content_hash"]:
                    raise ValueError("interrupted staging blob mismatch")
            else:
                # Immutable content-addressed blobs. No edits or replacements after linking.
                os.link(content, target)
            group_records[item["split"]].add(item["group_id"])
            provenance_lines.append(
                json.dumps(
                    {
                        "id": item["id"],
                        "group": item["group_id"],
                        "split": item["split"],
                        "source_evidence": json.loads(item["info"]),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                + "\n"
            )
            files.append(
                {
                    "path": str(rel),
                    "bytes": item["bytes"],
                    "sha256": item["content_hash"],
                    "group": item["group_id"],
                }
            )
        if sum(len(x) for x in group_records.values()) != len(set().union(*group_records.values())):
            raise ValueError("group leakage during snapshot")
        provenance = "".join(provenance_lines).encode()
        private_file(staging / "provenance.local.jsonl", provenance)
        save_json(
            staging / "manifest.local.json",
            {
                "layout_sha256": layout,
                "corpus": policy["dataset"],
                "status": suffix,
                "logical_sha256": logical,
                "provenance_sha256": digest(provenance),
                "files": files,
                "group_counts": {k: len(v) for k, v in group_records.items()},
                "blind_access": "only SHA-256 and size validation after split",
            },
        )
        self.verify_snapshot(staging)
        for part in group_records:
            sync_directory(staging / part)
        sync_directory(self.sealed)
        blind_dir = staging / "blind"
        if blind_dir.exists():
            blind_dir.chmod(0o500)
        staging.rename(final)
        sync_directory(store)
        return final.name

    @staticmethod
    def verify_snapshot(path):
        manifest = json.loads((path / "manifest.local.json").read_text())
        if (
            manifest.get("provenance_sha256")
            and sha_file(path / "provenance.local.jsonl") != manifest["provenance_sha256"]
        ):
            raise ValueError("snapshot provenance integrity")
        seen = {}
        aggregate = hashlib.sha256()
        for row in manifest["files"]:
            rel = Path(row["path"])
            if (
                len(rel.parts) != 2
                or rel.parts[0] not in {"train", "validation", "blind"}
                or not re.fullmatch(r"[a-f0-9]{64}", rel.name)
            ):
                raise ValueError("snapshot path")
            if row["group"] in seen and seen[row["group"]] != rel.parts[0]:
                raise ValueError("snapshot group leakage")
            seen[row["group"]] = rel.parts[0]
            if (path / rel).stat().st_size != row["bytes"] or sha_file(path / rel) != row["sha256"]:
                raise ValueError("snapshot content integrity")
            aggregate.update(
                (
                    rel.parts[0] + "|" + row["group"] + "|" + rel.name + "|" + row["sha256"] + "\n"
                ).encode()
            )
        if aggregate.hexdigest() != manifest["logical_sha256"]:
            raise ValueError("snapshot logical integrity")
        return manifest


def disk_guard(root, budget):
    usage = shutil.disk_usage(root)
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if usage.free < budget["min_free"] or size > budget["working_bytes"]:
        raise ValueError("disk space policy threshold")
    return {"free_bytes": usage.free, "work_logical_bytes": size}
