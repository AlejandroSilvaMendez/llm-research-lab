"""Restricted split access and reproducible training/evaluation metadata."""

import hashlib
import math
import platform
import re
import resource
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from itertools import batched
from pathlib import PurePosixPath

from llm_lab.data.acquisition import read_json, sha256, write_json
from llm_lab.data.storage import documents

from .core import SCHEMA_VERSION, SPECIAL_IDS, SPECIALS, ByteLevelBPE, json_digest

TRAIN = "train"
VALIDATION = "validation"
HELD_OUT = "test"
SPLITS = (TRAIN, VALIDATION)
WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
SHARD_NAME = re.compile(r"part-\d+\.parquet")


def validate_config(config):
    if config["vocab_sizes"] != [4096, 8192, 16384]:
        raise ValueError("Expected the three authorized vocabulary sizes")
    for key, lower, upper in (
        ("min_frequency", 1, 100),
        ("batch_size", 1, 256),
        ("rayon_threads", 1, 8),
    ):
        value = config[key]
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"Invalid tokenizer configuration: {key}")
    for key in ("embedding_dimensions", "reference_contexts"):
        values = config[key]
        if not values or any(type(item) is not int or item < 1 for item in values):
            raise ValueError(f"Invalid tokenizer configuration: {key}")


class ApprovedCorpus:
    """Check Phase 02 provenance without loading any held-out documents."""

    def __init__(self, dataset, published, config):
        self.dataset = dataset
        self.manifest = read_json(dataset / "manifest.json")
        baseline = read_json(published)
        self.logical_sha256 = config["corpus_logical_sha256"]
        checks = (
            "dataset_id",
            "schema_version",
            "logical_sha256",
            "shards",
            "statistics_sha256",
            "sources_sha256",
            "config_sha256",
        )
        if any(self.manifest[key] != baseline[key] for key in checks):
            raise ValueError("Local corpus manifest differs from the published baseline")
        if (
            self.manifest["logical_sha256"] != self.logical_sha256
            or self.manifest["dataset_id"] != config["dataset_id"]
            or self.manifest["schema_version"] != SCHEMA_VERSION
        ):
            raise ValueError("Unexpected corpus identity")
        self.shards = defaultdict(list)
        seen = set()
        for shard in self.manifest["shards"]:
            split = shard["split"]
            path = PurePosixPath(shard["path"])
            if (
                split not in (*SPLITS, HELD_OUT)
                or len(path.parts) != 2
                or path.parts[0] != split
                or not SHARD_NAME.fullmatch(path.name)
                or path in seen
            ):
                raise ValueError("Invalid or repeated corpus shard")
            seen.add(path)
            self.shards[split].append(shard)
        if set(self.shards) != {*SPLITS, HELD_OUT}:
            raise ValueError("Missing corpus split")

    def audit_integrity(self):
        """Read byte hashes only. Held-out Parquet is never decoded."""
        for name in ("statistics", "sources"):
            if sha256(self.dataset / f"{name}.json") != self.manifest[f"{name}_sha256"]:
                raise ValueError(f"Corpus {name} checksum mismatch")
        for split in (*SPLITS, HELD_OUT):
            self.verify_files(split)
        return {
            "dataset_id": self.manifest["dataset_id"],
            "logical_sha256": self.logical_sha256,
            "shards_checked": {name: len(items) for name, items in self.shards.items()},
            "manifest_sha256": sha256(self.dataset / "manifest.json"),
            "test_access": "opaque file checksum only; no reading of documents",
        }

    def verify_files(self, split):
        for shard in self.shards[split]:
            path = self.dataset / shard["path"]
            if (
                path.is_symlink()
                or path.stat().st_size != shard["bytes"]
                or sha256(path) != shard["sha256"]
            ):
                raise ValueError(f"Corpus shard integrity failure: {shard['path']}")

    def rows(self, split, columns):
        if split not in SPLITS:
            raise ValueError("Only train and validation documents are available in Phase 03")
        return documents(self.dataset, split, columns=columns)

    def row_count(self, split):
        return sum(shard["rows"] for shard in self.shards[split])


def peak_rss():
    # Linux / WSL reports ru_maxrss in KiB.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def train_tokenizer(corpus, config, vocab_size, output):
    if vocab_size not in config["vocab_sizes"]:
        raise ValueError("Vocabulary size is outside the experiment plan")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    corpus.verify_files(TRAIN)
    started = time.perf_counter()
    order = hashlib.sha256()
    counters = Counter()

    def texts():
        for row in corpus.rows(TRAIN, ["document_id", "content_sha256", "text"]):
            order.update(f"{row['document_id']}:{row['content_sha256']}\n".encode("ascii"))
            counters["documents"] += 1
            counters["utf8_bytes"] += len(row["text"].encode("utf-8"))
            yield row["text"]

    model = ByteLevelBPE.fit(
        texts(), vocab_size, min_frequency=config["min_frequency"], batch_size=config["batch_size"]
    )
    elapsed = time.perf_counter() - started
    if model.vocab_size != vocab_size or counters["documents"] != corpus.row_count(TRAIN):
        raise ValueError("Training did not reach the requested size or did not consume all train")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "implementation": "llm_lab.tokenizer.byte_bpe.v0.1",
        "dataset_id": config["dataset_id"],
        "corpus_logical_sha256": corpus.logical_sha256,
        "train_order_sha256": order.hexdigest(),
        "train": dict(counters),
        "train_split": TRAIN,
        "vocab_size": model.vocab_size,
        "special_tokens": SPECIALS,
        "special_ids": SPECIAL_IDS,
        "config_sha256": json_digest(config),
        "config": config,
        "signature": model.signatures,
        "algorithm": {
            "model": "BPE",
            "pre_tokenizer": "ByteLevel",
            "add_prefix_space": False,
            "use_regex": True,
            "normalizer": None,
            "decoder": "ByteLevel",
            "initial_alphabet_size": model.alphabet_coverage,
            "seed": None,
            "order": "manifest shard order, then Parquet row order",
            "implicit_special_tokens": False,
        },
        "versions": {name: version(name) for name in ("tokenizers", "pyarrow", "huggingface-hub")},
        "python": platform.python_version(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "train_seconds": round(elapsed, 6),
        "process_peak_rss_bytes": peak_rss(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tokenizer-", dir=output.parent) as scratch:
        from pathlib import Path

        staging = Path(scratch)
        model_path = staging / "tokenizer.json"
        model.save(model_path)
        metadata["tokenizer_sha256"] = sha256(model_path)
        metadata["tokenizer_size_bytes"] = model_path.stat().st_size
        write_json(staging / "metadata.json", metadata)
        ByteLevelBPE.load(staging)
        staging.rename(output)
    return metadata


class Metrics:
    def __init__(self, contexts):
        self.lengths = []
        self.documents = 0
        self.utf8_bytes = 0
        self.words = 0
        self.tokens = 0
        self.round_trips = 0
        self.token_ids = set()
        self.windows = dict.fromkeys(contexts, 0)
        self.sum_squared_lengths = 0

    def add(self, text, ids, decoded):
        size = len(ids)
        self.lengths.append(size)
        self.documents += 1
        self.utf8_bytes += len(text.encode("utf-8"))
        self.words += sum(1 for _ in WORDS.finditer(text))
        self.tokens += size
        self.round_trips += decoded == text
        self.token_ids.update(ids)
        self.sum_squared_lengths += size**2
        for context in self.windows:
            self.windows[context] += (size + context - 1) // context

    def summary(self):
        lengths = sorted(self.lengths)

        def percentile(fraction):
            return lengths[max(0, math.ceil(len(lengths) * fraction) - 1)]

        return {
            "documents": self.documents,
            "utf8_bytes": self.utf8_bytes,
            "words": self.words,
            "tokens": self.tokens,
            "tokens_per_byte": self.tokens / self.utf8_bytes,
            "bytes_per_token": self.utf8_bytes / self.tokens,
            "tokens_per_word": self.tokens / self.words,
            "round_trips_exact": self.round_trips,
            "distinct_token_ids": len(self.token_ids),
            "document_token_lengths": {
                "min": lengths[0],
                "p50": percentile(0.50),
                "p90": percentile(0.90),
                "p95": percentile(0.95),
                "p99": percentile(0.99),
                "max": lengths[-1],
                "mean": self.tokens / self.documents,
            },
            "document_windows_no_overlap": {str(key): value for key, value in self.windows.items()},
            "sum_squared_document_token_lengths": self.sum_squared_lengths,
        }


def evaluate(corpus, config, model, metadata, split):
    if split not in SPLITS:
        raise ValueError("The test split is reserved")
    if metadata["corpus_logical_sha256"] != corpus.logical_sha256 or metadata[
        "config_sha256"
    ] != json_digest(config):
        raise ValueError("Tokenizer was trained with a different experiment configuration")
    corpus.verify_files(split)
    started = time.perf_counter()
    contexts = config["reference_contexts"]
    counters = {lang: Metrics(contexts) for lang in ("global", "en", "es")}
    for batch in batched(corpus.rows(split, ["language", "text"]), config["batch_size"]):
        texts = [row["text"] for row in batch]
        ids = model.encode_batch(texts)
        decoded = model.decode_batch(ids)
        for row, text, row_ids, restored in zip(batch, texts, ids, decoded, strict=True):
            counters["global"].add(text, row_ids, restored)
            counters[row["language"]].add(text, row_ids, restored)
    total = counters["global"]
    if total.documents != corpus.row_count(split) or total.round_trips != total.documents:
        raise ValueError(f"Document count or round-trip failed on {split}")
    vocab = model.vocab_size
    return {
        "split": split,
        "vocab_size": vocab,
        "tokenizer_sha256": metadata["tokenizer_sha256"],
        "corpus_logical_sha256": corpus.logical_sha256,
        "byte_alphabet_coverage": model.alphabet_coverage,
        "control_tokens_emitted_from_text": 0,
        "by_language": {key: counter.summary() for key, counter in counters.items()},
        "shared_embedding_parameters": {str(d): vocab * d for d in config["embedding_dimensions"]},
        "output_logits_per_position": vocab,
        "fp32_output_bytes_single_sequence": {
            str(length): 4 * vocab * length for length in contexts
        },
        "evaluate_seconds": round(time.perf_counter() - started, 6),
        "process_peak_rss_bytes": peak_rss(),
    }
