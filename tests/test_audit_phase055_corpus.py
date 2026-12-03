"""FASE 05.5 audit: the held-out guard must see PyArrow reads; validation precedes publication."""

import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("tokenizers")

import pyarrow.parquet as pq  # noqa: E402
from test_training_corpus import build, corpus  # noqa: E402, F401

from llm_lab.data.storage import documents  # noqa: E402
from llm_lab.tokenizer import experiment  # noqa: E402
from llm_lab.train.cache import verify_cache  # noqa: E402


def readable_test_split(root):
    """Replace the unreadable placeholder with a valid shard, to prove the guard fires."""
    path = root / "dataset" / "test" / "part-00000.parquet"
    row = {"document_id": "t0", "content_sha256": "0" * 64, "language": "en", "text": "held"}
    pq.write_table(pa.Table.from_pylist([row]), path)


def test_pyarrow_reads_of_test_are_blocked_during_the_build(corpus, monkeypatch):  # noqa: F811
    root, _ = corpus
    readable_test_split(root)
    original = experiment.ApprovedCorpus.rows

    def leaking(self, split, columns):
        if split == "validation":
            list(documents(self.dataset, "test", columns=columns))
        return original(self, split, columns)

    monkeypatch.setattr(experiment.ApprovedCorpus, "rows", leaking)
    with pytest.raises(PermissionError, match="Held-out"):
        build(root)
    assert not (root / "cache").exists()
    # The guard is released afterwards.
    assert list(documents(root / "dataset", "test"))


def test_a_cache_that_fails_validation_is_never_published(corpus, monkeypatch):  # noqa: F811
    root, _ = corpus
    original = experiment.ApprovedCorpus.row_count
    monkeypatch.setattr(
        experiment.ApprovedCorpus, "row_count", lambda self, split: original(self, split) + 1
    )
    with pytest.raises(ValueError, match="consume every"):
        build(root)
    assert not (root / "cache").exists()
    assert not [path for path in root.iterdir() if path.name.startswith(".token-cache-")]


def test_a_valid_build_still_reports_no_held_out_access(corpus):  # noqa: F811
    root, _ = corpus
    result = build(root)
    assert result["held_out_files_opened"] == 0
    verify_cache(root / "cache")
