"""Token caches: BOS + content + EOS per document as uint16, with uint64 document offsets.

Only train and validation can be written or read. Standard library only, so that the data
interpreter can build a cache and the training interpreter can verify it.
"""

import hashlib
import json
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from array import array
from itertools import batched
from pathlib import Path

SCHEMA_VERSION = 1
SPLITS = ("train", "validation")
PAD, BOS, EOS, RESERVED = 0, 1, 2, 3
COMPLETE = "COMPLETE"


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _require_little_endian():
    if sys.byteorder != "little" or array("H").itemsize != 2 or array("Q").itemsize != 8:
        raise RuntimeError("Token caches require a little-endian platform with uint16 and uint64")


class SplitWriter:
    def __init__(self, directory, split, vocab_size):
        if split not in SPLITS:
            raise ValueError("Only train and validation may be cached")
        self.vocab_size = vocab_size
        self.ids_path = directory / f"{split}.ids.bin"
        self.offsets_path = directory / f"{split}.offsets.bin"
        self.stream = self.ids_path.open("wb")
        self.offsets = array("Q", [0])
        self.content_tokens = 0
        self.order = hashlib.sha256()

    def add(self, ids, key):
        if not ids:
            raise ValueError("A document must contain at least one content token")
        if min(ids) <= RESERVED or max(ids) >= self.vocab_size:
            raise ValueError("Content token is a control ID or outside the vocabulary")
        row = array("H", [BOS, *ids, EOS])
        row.tofile(self.stream)
        self.offsets.append(self.offsets[-1] + len(row))
        self.content_tokens += len(ids)
        self.order.update(f"{key}\n".encode("ascii"))

    def close(self):
        self.stream.close()
        with self.offsets_path.open("wb") as stream:
            self.offsets.tofile(stream)
        documents = len(self.offsets) - 1
        if not documents:
            raise ValueError("A split without documents cannot be cached")
        return {
            "documents": documents,
            "content_tokens": self.content_tokens,
            "stored_tokens": self.offsets[-1],
            # Every adjacent pair inside a document: BOS->first ... last->EOS.
            "transitions": self.offsets[-1] - documents,
            "ids_bytes": self.ids_path.stat().st_size,
            "offsets_bytes": self.offsets_path.stat().st_size,
            "ids_sha256": sha256_file(self.ids_path),
            "offsets_sha256": sha256_file(self.offsets_path),
            "order_sha256": self.order.hexdigest(),
        }


def write_cache(output, splits, *, vocab_size, kind, provenance, validate=None):
    """Publish a cache atomically. `splits` maps a split to an iterable of (key, ids).

    `validate(manifest)` runs on the staged cache and may raise; the cache is published only
    after every check has passed.
    """
    _require_little_endian()
    output = Path(output)
    if output.exists():
        raise ValueError(f"Cache already exists: {output}")
    if set(splits) != set(SPLITS) or kind not in ("corpus", "fixture"):
        raise ValueError("A cache holds exactly train and validation")
    if not 4 < vocab_size <= 65536:
        raise ValueError("Vocabulary does not fit in uint16")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    staging = Path(tempfile.mkdtemp(prefix=".token-cache-", dir=output.parent))
    try:
        summary = {}
        for split in SPLITS:
            writer = SplitWriter(staging, split, vocab_size)
            try:
                for key, ids in splits[split]:
                    writer.add(ids, key)
                summary[split] = writer.close()
            finally:
                writer.stream.close()
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "kind": kind,
            "format": "uint16 little-endian ids with BOS/EOS; uint64 offsets (documents + 1)",
            "vocab_size": vocab_size,
            "splits": summary,
            "provenance": provenance,
            "build_seconds": round(time.perf_counter() - started, 3),
            # Linux / WSL reports ru_maxrss in KiB.
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
        if validate is not None:
            validate(manifest)
        _write_json(staging / "manifest.json", manifest)
        (staging / COMPLETE).write_text(sha256_file(staging / "manifest.json") + "\n")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def verify_cache(directory, splits=SPLITS):
    """Return the manifest after checking completeness, sizes and hashes."""
    _require_little_endian()
    directory = Path(directory)
    marker = directory / COMPLETE
    if not marker.is_file():
        raise ValueError("Token cache is incomplete")
    if marker.read_text().strip() != sha256_file(directory / "manifest.json"):
        raise ValueError("Token cache manifest checksum mismatch")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != SCHEMA_VERSION or set(manifest["splits"]) != set(SPLITS):
        raise ValueError("Unsupported token cache")
    for split in splits:
        if split not in SPLITS:
            raise ValueError("The test split is reserved")
        entry = manifest["splits"][split]
        for part in ("ids", "offsets"):
            path = directory / f"{split}.{part}.bin"
            if (
                path.is_symlink()
                or path.stat().st_size != entry[f"{part}_bytes"]
                or sha256_file(path) != entry[f"{part}_sha256"]
            ):
                raise ValueError(f"Token cache integrity failure: {path.name}")
    return manifest


def cache_identity(manifest):
    return {
        "kind": manifest["kind"],
        "vocab_size": manifest["vocab_size"],
        **{
            f"{split}_{part}": manifest["splits"][split][f"{part}_sha256"]
            for split in SPLITS
            for part in ("ids", "offsets")
        },
    }


def synthetic_documents(seed, count, vocab_size, *, mean_length=300):
    """Authored random documents with a skewed length distribution and learnable structure."""
    generator = random.Random(seed)
    for index in range(count):
        length = 1 + min(int(generator.expovariate(1 / mean_length)), 8 * mean_length)
        start = generator.randrange(4, vocab_size)
        stride = generator.choice((1, 3, 7))
        ids = [4 + (start - 4 + stride * position) % (vocab_size - 4) for position in range(length)]
        yield f"fixture-{index}", ids


def build_fixture(output, *, seed=20261202, train=400, validation=40, vocab_size=8192, mean=300):
    splits = {
        "train": synthetic_documents(seed, train, vocab_size, mean_length=mean),
        "validation": synthetic_documents(seed + 1, validation, vocab_size, mean_length=mean),
    }
    provenance = {"generator": "synthetic_documents", "seed": seed, "mean_length": mean}
    return write_cache(output, splits, vocab_size=vocab_size, kind="fixture", provenance=provenance)


def _held_out(name):
    parts = Path(str(name)).parts
    return "test" in parts[:-1] and str(name).endswith(".parquet")


def build_corpus(output, tokenizer_config, artifact, model_config):
    """Tokenize approved train and validation documents. Held-out files are never opened.

    Two guards cover the build. PyArrow opens Parquet files in C++, which Python audit hooks
    never see, so the storage reader itself is wrapped; the audit hook still catches any
    Python-level open. Attempts raise PermissionError and are counted.
    """
    from llm_lab.data import storage

    attempts = []
    guard = {"active": True}

    def audit(event, arguments):
        if guard["active"] and event == "open" and _held_out(arguments[0]):
            attempts.append(str(arguments[0]))
            raise PermissionError("Held-out shard access is forbidden")

    reader = storage.parquet_documents

    def guarded_reader(path, *args, **kwargs):
        if guard["active"] and _held_out(path):
            attempts.append(str(path))
            raise PermissionError("Held-out shard access is forbidden")
        return reader(path, *args, **kwargs)

    # Integrity checks cover only train and validation files. Audit hooks cannot be removed,
    # so the guard is switched off when the build ends.
    sys.addaudithook(audit)
    storage.parquet_documents = guarded_reader
    try:
        manifest = _build_corpus(output, tokenizer_config, artifact, model_config)
    finally:
        guard["active"] = False
        storage.parquet_documents = reader
    return {**manifest, "held_out_files_opened": len(attempts)}


def _build_corpus(output, tokenizer_config, artifact, model_config):
    from llm_lab.data.acquisition import read_json
    from llm_lab.tokenizer.core import ByteLevelBPE
    from llm_lab.tokenizer.experiment import ApprovedCorpus

    config = read_json(Path(tokenizer_config))
    model = read_json(Path(model_config))
    tokenizer, metadata = ByteLevelBPE.load(Path(artifact))
    if metadata["tokenizer_sha256"] != model["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the one fixed by the model configuration")
    corpus = ApprovedCorpus(
        Path(config["dataset_path"]), Path(config["published_manifest"]), config
    )
    if metadata["corpus_logical_sha256"] != corpus.logical_sha256:
        raise ValueError("Tokenizer was fitted on a different corpus")
    for split in SPLITS:
        corpus.verify_files(split)
    languages = {split: {} for split in SPLITS}

    def rows(split):
        columns = ["document_id", "content_sha256", "language", "text"]
        for batch in batched(corpus.rows(split, columns), config["batch_size"]):
            encoded = tokenizer.encode_batch([row["text"] for row in batch])
            for row, ids in zip(batch, encoded, strict=True):
                counts = languages[split].setdefault(row["language"], [0, 0])
                counts[0] += 1
                counts[1] += len(ids)
                yield f"{row['document_id']}:{row['content_sha256']}", ids

    def git(*command):
        return subprocess.check_output(["git", *command], text=True).strip()

    provenance = {
        "dataset_id": config["dataset_id"],
        "corpus_logical_sha256": corpus.logical_sha256,
        "tokenizer_sha256": metadata["tokenizer_sha256"],
        "order": "manifest shard order, then Parquet row order",
        "expected_train_order_sha256": metadata["train_order_sha256"],
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
    }
    def validate(manifest):
        # Runs before publication: a cache that fails here never becomes COMPLETE.
        for split in SPLITS:
            if manifest["splits"][split]["documents"] != corpus.row_count(split):
                raise ValueError(f"Cache did not consume every {split} document")
        if manifest["splits"]["train"]["order_sha256"] != metadata["train_order_sha256"]:
            raise ValueError("Cached train order differs from the tokenizer fitting order")

    manifest = write_cache(
        output,
        {split: rows(split) for split in SPLITS},
        vocab_size=tokenizer.vocab_size,
        kind="corpus",
        provenance=provenance,
        validate=validate,
    )
    return {**manifest, "documents_and_content_tokens_by_language": languages}
