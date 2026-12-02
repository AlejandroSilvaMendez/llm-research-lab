import json
import os
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llm_lab.data import storage
from llm_lab.data.acquisition import sha256, write_json
from llm_lab.tokenizer.core import CONTROL_IDS, SPECIAL_IDS, SPECIALS, ByteLevelBPE
from llm_lab.tokenizer.experiment import ApprovedCorpus, evaluate, train_tokenizer

FIXTURES = [
    "",
    "  espacios   iniciales y finales  ",
    "línea 1\r\nlínea 2\n\ttab",
    "Español: ñ, á, ü. Café y Cafe\u0301.",
    "😀👩‍💻🇪🇸 ∑_{i=1}^n xᵢ² ≥ 0",
    "English, 中文, العربية, русский.",
    "\u0000\u00a0\u200b\u2028\ufeff",
    " ".join(SPECIALS.values()),
]
TRAIN_TEXT = FIXTURES + ["The quick fox salta sobre el perro. La luna brilla."] * 3


@pytest.fixture
def bpe():
    return ByteLevelBPE.fit(TRAIN_TEXT, 290, min_frequency=1)


@pytest.mark.parametrize("text", FIXTURES)
def test_round_trip_and_control_ids(bpe, text):
    ids = bpe.encode(text)
    assert all(0 <= token < bpe.vocab_size for token in ids)
    assert not CONTROL_IDS.intersection(ids)
    assert bpe.decode(ids) == text
    assert bpe.encode(text, boundaries=True) == [SPECIAL_IDS["bos"], *ids, SPECIAL_IDS["eos"]]
    assert bpe.decode(bpe.encode(text, boundaries=True)) == text
    assert bpe.alphabet_coverage == 256
    assert SPECIAL_IDS == {"pad": 0, "bos": 1, "eos": 2, "reserved_0": 3}


def test_determinism_save_load_and_invalid_ids(bpe, tmp_path):
    repeat = ByteLevelBPE.fit(TRAIN_TEXT, 290, min_frequency=1)
    assert bpe.signatures == repeat.signatures
    model_path = tmp_path / "tokenizer.json"
    bpe.save(model_path)
    write_json(
        tmp_path / "metadata.json",
        {
            "schema_version": 1,
            "tokenizer_sha256": sha256(model_path),
            "signature": bpe.signatures,
            "vocab_size": bpe.vocab_size,
        },
    )
    restored, _ = ByteLevelBPE.load(tmp_path)
    assert restored.encode_batch(FIXTURES) == bpe.encode_batch(FIXTURES)
    for bad in ([-1], [True], [bpe.vocab_size], ["1"]):
        with pytest.raises(ValueError, match="Invalid token ID"):
            restored.decode(bad)

    text = "  ñ\r\n" + SPECIALS["eos"] + " 😀 "
    command = [sys.executable, "-m", "llm_lab.tokenizer"]
    env = {**os.environ, "RAYON_NUM_THREADS": "2"}
    encoded = subprocess.check_output(
        [*command, "encode", "--artifact", str(tmp_path)], input=text.encode(), env=env
    )
    decoded = subprocess.check_output(
        [*command, "decode", "--artifact", str(tmp_path)], input=encoded, env=env
    )
    assert decoded == text.encode()
    model_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ByteLevelBPE.load(tmp_path)


def dataset_plan(root):
    data = root / "dataset"
    data.mkdir()
    shards = []
    for split, texts in {
        "train": ["The quick fox jumps.", "La luna brilla con claridad."],
        "validation": ["An example.", "Un ejemplo español."],
        "test": ["The held out split.", "Conjunto reservado."],
    }.items():
        relative = f"{split}/part-00000.parquet"
        path = data / relative
        path.parent.mkdir()
        pq.write_table(
            pa.table(
                {
                    "text": texts,
                    "language": ["en", "es"],
                    "document_id": ["identifier01", "identifier02"],
                    "content_sha256": ["digest01", "digest02"],
                }
            ),
            path,
        )
        shards.append(
            {
                "path": relative,
                "split": split,
                "bytes": path.stat().st_size,
                "rows": 2,
                "sha256": sha256(path),
            }
        )
    for name in ("statistics", "sources"):
        write_json(data / f"{name}.json", {})
    manifest = {
        "dataset_id": "fixture",
        "schema_version": 1,
        "logical_sha256": "fixture-digest",
        "config_sha256": "fixture-config",
        "shards": shards,
        **{f"{name}_sha256": sha256(data / f"{name}.json") for name in ("statistics", "sources")},
    }
    write_json(data / "manifest.json", manifest)
    published = root / "published.json"
    write_json(published, json.loads((data / "manifest.json").read_text()))
    config = {
        "dataset_id": "fixture",
        "corpus_logical_sha256": "fixture-digest",
        "batch_size": 2,
        "min_frequency": 1,
        "vocab_sizes": [260],
        "embedding_dimensions": [128],
        "reference_contexts": [256],
    }
    return data, published, config


def test_training_and_evaluation_split_isolation(tmp_path, monkeypatch):
    data, published, config = dataset_plan(tmp_path)
    corpus = ApprovedCorpus(data, published, config)
    opened = []
    hashed = []
    original = storage.parquet_documents

    def watch(path, columns=None):
        opened.append(path.parent.name)
        return original(path, columns)

    def watch_hash(path):
        if path.suffix == ".parquet":
            hashed.append(path.parent.name)
        return sha256(path)

    monkeypatch.setattr(storage, "parquet_documents", watch)
    monkeypatch.setattr("llm_lab.tokenizer.experiment.sha256", watch_hash)
    assert corpus.audit_integrity()["shards_checked"] == {"train": 1, "validation": 1, "test": 1}
    assert hashed == ["train", "validation", "test"]
    assert opened == []
    hashed.clear()
    output = tmp_path / "tokenizer"
    info = train_tokenizer(corpus, config, 260, output)
    assert opened == hashed == ["train"]
    assert info["train"]["documents"] == 2
    opened.clear()
    hashed.clear()
    model, info = ByteLevelBPE.load(output)
    result = evaluate(corpus, config, model, info, "validation")
    assert opened == hashed == ["validation"]
    assert result["by_language"]["global"]["round_trips_exact"] == 2
    assert result["shared_embedding_parameters"]["128"] == 260 * 128
    with pytest.raises(ValueError, match="reserved"):
        evaluate(corpus, config, model, info, "test")
    with pytest.raises(ValueError, match="Only train"):
        corpus.rows("test", ["text"])
    assert opened == hashed == ["validation"]


def test_corpus_integrity_rejects_mutation(tmp_path):
    data, published, config = dataset_plan(tmp_path)
    corpus = ApprovedCorpus(data, published, config)
    with (data / "train/part-00000.parquet").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="Corpus shard integrity failure"):
        corpus.verify_files("train")
