"""Corpus cache construction over a miniature approved corpus with an unreadable test split."""

import hashlib
import json

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pytest.importorskip("tokenizers")

import pyarrow.parquet as pq  # noqa: E402

from llm_lab.data.acquisition import sha256  # noqa: E402
from llm_lab.tokenizer.core import SCHEMA_VERSION, ByteLevelBPE  # noqa: E402
from llm_lab.train.cache import build_corpus, verify_cache  # noqa: E402

TEXTS = {
    "train": ["A small authored document about the laboratory.", "Un texto propio breve."] * 3,
    "validation": ["Another authored validation sentence."],
}


@pytest.fixture
def corpus(tmp_path):
    dataset = tmp_path / "dataset"
    shards = []
    order = hashlib.sha256()
    for split, texts in TEXTS.items():
        (dataset / split).mkdir(parents=True)
        rows = [
            {
                "document_id": f"{split}{index}",
                "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "language": "en",
                "text": text,
            }
            for index, text in enumerate(texts)
        ]
        if split == "train":
            for row in rows:
                order.update(f"{row['document_id']}:{row['content_sha256']}\n".encode())
        path = dataset / split / "part-00000.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        shards.append((split, path, len(rows)))
    (dataset / "test").mkdir()
    held_out = dataset / "test" / "part-00000.parquet"
    held_out.write_bytes(b"not a parquet file")
    shards.append(("test", held_out, 1))
    manifest = {
        "dataset_id": "DATASET-TEST",
        "schema_version": 1,
        "logical_sha256": "a" * 64,
        "statistics_sha256": "b" * 64,
        "sources_sha256": "c" * 64,
        "config_sha256": "d" * 64,
        "shards": [
            {
                "split": split,
                "path": f"{split}/{path.name}",
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "rows": rows,
            }
            for split, path, rows in shards
        ],
    }
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    artifact = tmp_path / "tokenizer"
    artifact.mkdir()
    tokenizer = ByteLevelBPE.fit(TEXTS["train"], 300)
    tokenizer.save(artifact / "tokenizer.json")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer_sha256": sha256(artifact / "tokenizer.json"),
        "signature": tokenizer.signatures,
        "vocab_size": tokenizer.vocab_size,
        "corpus_logical_sha256": "a" * 64,
        "train_order_sha256": order.hexdigest(),
    }
    (artifact / "metadata.json").write_text(json.dumps(metadata))
    config = {
        "dataset_id": "DATASET-TEST",
        "dataset_path": str(dataset),
        "published_manifest": str(dataset / "manifest.json"),
        "corpus_logical_sha256": "a" * 64,
        "batch_size": 4,
    }
    (tmp_path / "tokenizer-config.json").write_text(json.dumps(config))
    (tmp_path / "model.json").write_text(
        json.dumps({"tokenizer_sha256": metadata["tokenizer_sha256"]})
    )
    return tmp_path, tokenizer


def build(root, name="cache"):
    return build_corpus(
        root / name, root / "tokenizer-config.json", root / "tokenizer", root / "model.json"
    )


def test_corpus_cache_matches_the_tokenizer_and_skips_test(corpus):
    root, tokenizer = corpus
    result = build(root)
    assert result["held_out_files_opened"] == 0 and result["kind"] == "corpus"
    manifest = verify_cache(root / "cache")
    for split, texts in TEXTS.items():
        expected = [[1, *tokenizer.encode(text), 2] for text in texts]
        ids = np.fromfile(root / "cache" / f"{split}.ids.bin", dtype="<u2")
        assert ids.tolist() == [item for row in expected for item in row]
        assert manifest["splits"][split]["documents"] == len(texts)
    assert build(root, "again")["splits"] == result["splits"]
    # The guard is released afterwards.
    assert (root / "dataset" / "test" / "part-00000.parquet").read_bytes()


@pytest.mark.parametrize("target", ["model", "shard"])
def test_corpus_cache_rejects_hash_mismatches(corpus, target):
    root, _ = corpus
    if target == "model":
        (root / "model.json").write_text(json.dumps({"tokenizer_sha256": "0" * 64}))
    else:
        path = root / "dataset" / "train" / "part-00000.parquet"
        path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        build(root)
    assert not (root / "cache").exists()
