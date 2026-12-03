"""The only code path that reads test documents, authorized for FASE 07 evaluation.

The training guards are unchanged: `FragmentSet`, the token cache and the tokenizer
experiment keep rejecting the test split. Test is tokenized with the fixed tokenizer into a
separate local directory that no training code reads. Rows and IDs are never printed.
"""

import hashlib
import json
import shutil
import tempfile
from itertools import batched
from pathlib import Path

import numpy as np

from llm_lab.data.acquisition import read_json
from llm_lab.data.storage import documents
from llm_lab.tokenizer.core import ByteLevelBPE
from llm_lab.tokenizer.experiment import ApprovedCorpus
from llm_lab.train.batching import FragmentSet
from llm_lab.train.cache import BOS, EOS, RESERVED, sha256_file
from llm_lab.train.config import ROOT

AUTHORIZATION = "FASE-07"
LANGUAGES = ("en", "es")
COLUMNS = ["document_id", "content_sha256", "language", "text"]
PARTS = {"ids": "<u2", "offsets": "<u8", "languages": "u1", "bytes": "<u4"}


class Documents:
    """Tokenized documents of one split: ids, offsets, language index and UTF-8 bytes."""

    def __init__(self, ids, offsets, languages, sizes):
        self.ids = ids
        self.offsets = offsets.astype(np.int64)
        self.languages = languages
        self.sizes = sizes.astype(np.int64)
        if not len(languages) == len(sizes) == len(self.offsets) - 1:
            raise ValueError("Document annotations disagree with the offsets")

    def __len__(self):
        return len(self.languages)


class DocumentFragments(FragmentSet):
    """The training fragmentation (context 512, stride 511) over in-memory documents."""

    def __init__(self, docs, context):  # Does not call the split-restricted constructor.
        if context < 2:
            raise ValueError("context must hold at least one transition")
        self.context = context
        self.ids = docs.ids
        lengths = np.diff(docs.offsets)
        if docs.offsets[0] != 0 or docs.offsets[-1] != len(docs.ids) or (lengths < 3).any():
            raise ValueError("Inconsistent document offsets")
        stride = context - 1
        per_document = -(-(lengths - 1) // stride)
        document = np.repeat(np.arange(len(lengths)), per_document)
        first = np.cumsum(per_document) - per_document
        within = (np.arange(per_document.sum()) - first[document]) * stride
        self.document = document
        self.starts = docs.offsets[document] + within
        self.lengths = np.minimum(context, lengths[document] - within).astype(np.int64)
        self.documents = len(lengths)
        self.transitions = int((lengths - 1).sum())
        if int((self.lengths - 1).sum()) != self.transitions or (self.lengths < 2).any():
            raise ValueError("Fragments do not cover every transition exactly once")


def approved_corpus(protocol, root=ROOT):
    config = read_json(root / protocol["tokenizer_config"])
    corpus = ApprovedCorpus(
        root / config["dataset_path"], root / config["published_manifest"], config
    )
    if corpus.logical_sha256 != protocol["corpus_logical_sha256"]:
        raise ValueError("Corpus differs from the frozen protocol")
    return corpus


def cached_split(cache, split):
    """ids and offsets of the existing train or validation cache."""
    cache = Path(cache)
    ids = np.memmap(cache / f"{split}.ids.bin", dtype="<u2", mode="r")
    offsets = np.fromfile(cache / f"{split}.offsets.bin", dtype="<u8")
    return ids, offsets


def annotate_validation(corpus, cache, manifest):
    """Language and size per validation document, verified against the cached order."""
    order = hashlib.sha256()
    languages, sizes = [], []
    for row in documents(corpus.dataset, "validation", columns=COLUMNS):
        order.update(f"{row['document_id']}:{row['content_sha256']}\n".encode("ascii"))
        languages.append(LANGUAGES.index(row["language"]))
        sizes.append(len(row["text"].encode("utf-8")))
    if order.hexdigest() != manifest["splits"]["validation"]["order_sha256"]:
        raise ValueError("Validation order differs from the token cache")
    ids, offsets = cached_split(cache, "validation")
    return Documents(ids, offsets, np.array(languages, np.uint8), np.array(sizes, np.uint32))


def _tokenize(rows, tokenizer, batch_size):
    ids, offsets, languages, sizes = [], [0], [], []
    order = hashlib.sha256()
    for batch in batched(rows, batch_size):
        encoded = tokenizer.encode_batch([row["text"] for row in batch])
        for row, content in zip(batch, encoded, strict=True):
            if not content or min(content) <= RESERVED:
                raise ValueError("A document without literal content tokens")
            ids.append(np.array([BOS, *content, EOS], dtype="<u2"))
            offsets.append(offsets[-1] + len(content) + 2)
            languages.append(LANGUAGES.index(row["language"]))
            sizes.append(len(row["text"].encode("utf-8")))
            order.update(f"{row['document_id']}:{row['content_sha256']}\n".encode("ascii"))
    arrays = {
        "ids": np.concatenate(ids),
        "offsets": np.array(offsets, "<u8"),
        "languages": np.array(languages, "u1"),
        "bytes": np.array(sizes, "<u4"),
    }
    return arrays, order.hexdigest()


def build_test_cache(output, protocol, *, authorization, root=ROOT):
    """Tokenize the test split once into a directory used only by this evaluator."""
    if authorization != AUTHORIZATION:
        raise PermissionError(f"Reading test documents requires the {AUTHORIZATION} authorization")
    output = Path(output)
    if output.exists():
        raise ValueError(f"Test cache already exists: {output}")
    corpus = approved_corpus(protocol, root)
    integrity = corpus.audit_integrity()  # File hashes of every shard before decoding any.
    tokenizer, metadata = ByteLevelBPE.load(root / protocol["tokenizer"])
    if metadata["tokenizer_sha256"] != protocol["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the frozen protocol")
    rows = documents(corpus.dataset, "test", columns=COLUMNS)
    arrays, order = _tokenize(rows, tokenizer, 64)
    if len(arrays["languages"]) != corpus.row_count("test"):
        raise ValueError("Not every test document was consumed")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".eval-cache-", dir=output.parent))
    try:
        files = {}
        for name, array in arrays.items():
            path = staging / f"test.{name}.bin"
            array.tofile(path)
            files[name] = sha256_file(path)
        manifest = {
            "split": "test",
            "use": "FASE 07 evaluation only; never training, fitting or selection",
            "documents": len(arrays["languages"]),
            "stored_tokens": len(arrays["ids"]),
            "order_sha256": order,
            "files_sha256": files,
            "corpus_logical_sha256": corpus.logical_sha256,
            "corpus_manifest_sha256": integrity["manifest_sha256"],
            "tokenizer_sha256": metadata["tokenizer_sha256"],
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def load_test_cache(directory, protocol):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["tokenizer_sha256"] != protocol["tokenizer_sha256"]:
        raise ValueError("Test cache was built with another tokenizer")
    arrays = {}
    for name, dtype in PARTS.items():
        path = directory / f"test.{name}.bin"
        if sha256_file(path) != manifest["files_sha256"][name]:
            raise ValueError(f"Test cache integrity failure: {name}")
        arrays[name] = np.fromfile(path, dtype=dtype)
    return Documents(
        arrays["ids"], arrays["offsets"], arrays["languages"], arrays["bytes"]
    ), manifest
