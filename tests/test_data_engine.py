import io
import random
import string

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llm_lab.data.acquisition import cache_path, fetch, read_json, registry, sha256, transfer_bytes
from llm_lab.data.catalog import make_catalog, remember
from llm_lab.data.document import Rejected, digest, identify, normalize, quality
from llm_lab.data.pipeline import build, check_config
from llm_lab.data.storage import audit_near_duplicates, documents, validate

BASE = {
    "en": "The history of this region was recorded in a series of books and maps with notes "
    "from the people who lived in the area. The records have been preserved by the local library "
    "for the benefit of those who study the landscape and its changes.",
    "es": "La historia de la región fue escrita en los libros de la biblioteca, con mapas "
    "que muestran las montañas y que explican los cambios en sus paisajes. El estudio se "
    "publicó para que la población tenga acceso a las fuentes sobre el pasado.",
}


@pytest.fixture
def config():
    return read_json(__import__("pathlib").Path("configs/data/gen00.json"))


def test_normalization_preserves_structure():
    text, flags = normalize("\r\n A\u0301rbol  \r\n\t- π ≥ 0\x00\r\n")
    assert text == " Árbol\n\t- π ≥ 0"
    assert set(flags) == {
        "line_endings",
        "unicode_nfc",
        "control_characters",
        "trailing_spaces_or_empty_edges",
    }


@pytest.mark.parametrize(
    ("raw", "reason"), [("\t \r\n", "empty_text"), ("bad\ufffd", "corrupt_text")]
)
def test_invalid_text(raw, reason):
    with pytest.raises(Rejected, match=reason):
        normalize(raw)


def test_language_resolution(config):
    filters = config["filters"]
    for language, text in BASE.items():
        assert identify(text.casefold().split(), language, filters) == language
    with pytest.raises(Rejected, match="language_disagreement"):
        identify(BASE["en"].casefold().split(), "es", filters)
    with pytest.raises(Rejected, match="ambiguous_or_bilingual"):
        identify(["the", "los"] * 20, "es", filters)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("-----BEGIN PRIVATE KEY-----", "potential_secret"),
        ("Contact sample.person@example.invalid", "potential_sensitive_personal_data"),
        ("<script>fixture</script>", "html_residue"),
        ("buy now and buy now", "spam_or_navigation"),
    ],
)
def test_privacy_and_quality(config, text, reason):
    raw = (BASE["en"] + "\n" + text) * 2
    with pytest.raises(Rejected, match=reason):
        quality(raw, len(raw), config["filters"])


def test_size_limits(config):
    for text, reason in [("abc", "too_short"), ("a" * 131073, "too_long")]:
        with pytest.raises(Rejected, match=reason):
            quality(text, len(text), config["filters"])
    config["transfer_limit_bytes"] = 1
    with pytest.raises(ValueError, match="Invalid Wikipedia shard"):
        check_config(config)


def test_exact_and_approximate_duplicates(config, tmp_path):
    db = make_catalog(tmp_path / "catalog.sqlite")
    settings = config["filters"]
    first = {
        "document_id": "first",
        "content_sha256": "a",
        "language": "en",
        "normalized_size_bytes": 1000,
    }
    keys = tuple(range(24))
    remember(db, first, keys, 7, settings)
    with pytest.raises(Rejected, match="exact_duplicate"):
        remember(db, {**first, "document_id": "second"}, keys, 7, settings)
    with pytest.raises(Rejected, match="near_duplicate"):
        remember(
            db,
            {**first, "document_id": "second", "content_sha256": "b"},
            (*keys[:-1], 25),
            7,
            settings,
        )
    remember(
        db,
        {**first, "document_id": "third", "content_sha256": "c"},
        tuple(range(30, 54)),
        7,
        settings,
    )
    db.close()


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


def test_transfer_retries_partial_and_budget(config, tmp_path):
    source = next(registry(config))
    source.update(size=6, sha256=digest("abcdef"))
    config.update(transfer_limit_bytes=6, storage_limit_bytes=100_000)
    attempts = []

    def opener(request):
        attempts.append(request)
        if len(attempts) == 1:
            raise OSError("offline fixture")
        if len(attempts) == 2:
            return Response(b"abc", 200, {"Content-Length": "6"})
        assert request.get_header("Range") == "bytes=3-"
        return Response(b"def", 206, {"Content-Range": "bytes 3-5/6", "Content-Length": "3"})

    target = fetch(tmp_path, source, config, opener=opener, pause=lambda _: None)
    assert target.read_bytes() == b"abcdef"
    assert len(attempts) == 3
    assert transfer_bytes(tmp_path) == 6
    with pytest.raises(ValueError, match="remaining transfer budget"):
        fetch(tmp_path, {**source, "sha256": digest("123456")}, config, opener=opener)
    with pytest.raises(ValueError, match="storage budget"):
        fetch(
            tmp_path,
            {**source, "sha256": digest("123456")},
            {**config, "transfer_limit_bytes": 12, "storage_limit_bytes": 1},
            opener=lambda _: Response(b"123456", 200, {"Content-Length": "6"}),
        )


def fixture_plan(config, tmp_path):
    config.update(
        dataset_id="EXP-DATA-001",
        target_bytes_per_language=32000,
        minimum_bytes=53000,
        batch_rows=16,
        output_shard_rows=60,
    )
    config["sources"][0]["shards"] = config["sources"][0]["shards"][::2]
    for lang, shard in zip(("en", "es"), config["sources"][0]["shards"], strict=True):
        rows = []
        for index in range(150):
            rng = random.Random(index)
            suffix = " ".join("".join(rng.choices(string.ascii_lowercase, k=7)) for _ in range(80))
            rows.append(
                {
                    "id": str(index),
                    "text": BASE[lang] + " " + suffix,
                    "url": f"https://{lang}.wikipedia.org/wiki/Fixture_{index}",
                }
            )
            if index % 15 == 0:
                rows.append({**rows[-1], "id": f"dup-{index}"})
                rows.append({**rows[-1], "id": f"corrupt-{index}", "text": "\ufffd"})
                rows.append({**rows[-1], "id": f"blank-{index}", "text": " "})
                rows.append(
                    {
                        **rows[-1],
                        "id": f"bilingual-{index}",
                        "text": BASE["en"] + " " + BASE["es"] + " " + suffix,
                    }
                )
                rows.append({**rows[-1], "id": f"missing-{index}", "url": None})
        path = tmp_path / f"{lang}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=40)
        shard.update(size=path.stat().st_size, sha256=sha256(path))
        for root in (tmp_path / "data", tmp_path / "replay"):
            cache = cache_path(root, shard)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(path.read_bytes())
    check_config(config)
    return config


def test_fixture_pipeline_integrity_and_resume(config, tmp_path, monkeypatch):
    from llm_lab.data import pipeline

    cfg = fixture_plan(config, tmp_path)
    root = tmp_path / "data"
    monkeypatch.setattr(
        pipeline, "git", lambda arguments: "fixture" if "rev-parse" in arguments else ""
    )
    original = pipeline.process_shard

    def interrupt(*args):
        original(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "process_shard", interrupt)
    with pytest.raises(KeyboardInterrupt):
        build(root, cfg)
    assert not (root / cfg["dataset_id"]).exists()

    monkeypatch.setattr(pipeline, "process_shard", original)
    result = build(root, cfg, resume=True)
    replay = build(tmp_path / "replay", cfg)
    assert result == replay
    dataset = root / cfg["dataset_id"]
    assert validate(dataset) == result
    assert audit_near_duplicates(dataset) == {
        "documents_checked": result["documents"],
        "duplicates": 0,
    }
    stats = read_json(dataset / "statistics.json")
    assert stats["rejection_reasons"]["exact_duplicate"] > 0
    assert stats["rejection_reasons"]["corrupt_text"] > 0
    assert stats["rejection_reasons"]["ambiguous_or_bilingual"] > 0
    assert stats["rejection_reasons"]["missing_source_metadata"] > 0
    splits = [
        {row["document_id"] for row in documents(dataset, name, columns=["document_id"])}
        for name in ("train", "validation", "test")
    ]
    assert sum(len(split) for split in splits) == len(set.union(*splits))
    shard = next((dataset / "train").glob("*.parquet"))
    with shard.open("r+b") as stream:
        stream.seek(10)
        stream.write(b"fixture")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        validate(dataset)
