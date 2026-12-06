"""Local synthetic fixtures for eligibility, source resolution and exact accounting."""
import json
from hashlib import sha256
from fractions import Fraction
import sqlite3

import pytest

from catalog import Protection, Reader, alias_keys, digest
from llm_lab.data.v2.g12_catalog import pack
from mixtures import Doc, align, cell_flow
from quality import metrics


@pytest.mark.parametrize("field,column", [
    ("id", "id"), ("group", "group_id"), ("fingerprint", "fingerprint"), ("sha256", "content_hash"),
])
def test_registry_overrides_train_flag(tmp_path, field, column):
    path = tmp_path / "registry.json"
    entry = {("source_text_sha256" if field == "sha256" else field): "reserved"}
    path.write_text(json.dumps({"schema": "p5-exclusions-v1", "entries": [entry]}))
    guard = Protection()
    guard.registry(path, digest(path), "fixture")
    row = {"id": "1", "group_id": "2", "fingerprint": "3", "content_hash": "4", "split": "train"}
    assert not guard.metadata_matches(row, {})
    assert guard.metadata_matches({**row, column: "reserved"}, {}) == [field]
    with pytest.raises(ValueError, match="hash mismatch"):
        guard.registry(path, "0" * 64, "bad registry")


def test_work_aliases_use_identifying_queries():
    held = "https://www.boe.es/buscar/act.php?id=BOE-A-2026-1"
    eligible = "https://www.boe.es/buscar/act.php?id=BOE-A-2026-2"
    guard = Protection()
    for alias in alias_keys({"url": held, "aliases": ["boe.es/buscar/act.php"]}):
        guard.add("alias", alias, "fixture")
    row = {"id": "1", "group_id": "2", "fingerprint": "3", "content_hash": "4", "split": "train"}
    assert guard.metadata_matches(row, {"origin_url": held}) == ["alias"]
    assert not guard.metadata_matches(row, {"url": eligible, "aliases": ["boe.es/buscar/act.php"]})


def test_shared_band_matches_only_admitted_train():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            ATTACH DATABASE ':memory:' AS add1;
            CREATE TABLE main.documents(id, shingles, split);
            CREATE TABLE main.bands(band, document_id);
            CREATE TABLE main.base_eligible(id);
            CREATE TABLE add1.documents(id, shingles, split);
            CREATE TABLE add1.bands(band, document_id);
            INSERT INTO base_eligible VALUES ('base-ok'), ('validation');
        """)
        for namespace, identity, split in (
            ("main", "base-ok", "train"), ("main", "validation", "validation"),
            ("main", "base-outside", "train"), ("add1", "added-ok", "train"),
            ("add1", "test", "test_reserved"),
        ):
            db.execute(f"INSERT INTO {namespace}.documents VALUES (?,?,?)",
                       (identity, pack(set(range(1, 11))), split))
            db.execute(f"INSERT INTO {namespace}.bands VALUES ('common-band',?)", (identity,))
        guard = Protection()
        guard.signatures["fixture"] = (("common-band",), set(range(1, 11)))
        matches, compared = guard.bands_matches(db)
        assert compared == 2
        assert matches == {key: {"jaccard", "containment"} for key in ("base-ok", "added-ok")}


def test_reader_enforces_whitelist_and_digest(tmp_path):
    base, added = tmp_path / "base", tmp_path / "added"
    base.mkdir()
    added.mkdir()
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE docs(id, origin, bytes, content_hash)")
        for i, (directory, origin) in enumerate(((base, "base"), (added, "adiciones")), start=1):
            identifier = str(i) * 64
            body = bytes([i]) * 10
            (directory / identifier).write_bytes(body)
            db.execute("INSERT INTO docs VALUES (?,?,?,?)",
                       (identifier, origin, len(body), sha256(body).hexdigest()))
        reserved = "3" * 64
        (base / reserved).write_bytes(b"synthetic reserved")
        reader = Reader(db, {"base": base, "adiciones": added})
        assert reader.bytes_for("1" * 64) == bytes([1]) * 10
        assert reader.bytes_for("2" * 64) == bytes([2]) * 10
        with pytest.raises(ValueError, match="allowlist"):
            reader.bytes_for(reserved)
        (added / ("2" * 64)).write_bytes(b"0" * 10)
        with pytest.raises(ValueError, match="digest"):
            reader.bytes_for("2" * 64)


def test_transport_keeps_family_cap_and_counts_minimum_addition():
    caps = {"encyclopedia": Fraction(3, 5), "education": Fraction(3, 5)}
    cells = {("encyclopedia", "familia1"): 30, ("education", "familia2"): 5}
    assert cell_flow(cells, 100, caps)[0] == 80
    sent, allocation, addition = cell_flow(cells, 100, caps, add_supply=True)
    assert sent == 100
    assert sum(allocation.values()) == 80
    assert addition == {"education": 20}


def test_balance_removes_complete_exposure():
    def doc(identity, lang, size):
        return Doc(identity, lang, "prose", "family", "source", "", "group", size, size-2, size-1, b"rank")
    x, y, z = doc("x", "en", 12), doc("y", "es", 12), doc("z", "en", 5)
    selected = {"en": {"x": (x, 1), "z": (z, 1)}, "es": {"y": (y, 1)}}
    align(selected)
    assert selected == {"en": {"x": (x, 1)}, "es": {"y": (y, 1)}}


def test_quality_distinguishes_corruption_from_explanation():
    assert metrics("Texto roto " + "\uFFFD" * 4, "prose")["class"] == "C"
    lesson = "Por ejemplo, paso 1: calcula una media. Paso 2: interpreta el resultado."
    result = metrics(lesson, "education")
    assert result["explanatory_per_1000"] > 0
    assert "corruption" not in result["flags"]


def test_engine_cache_consumes_both_origins_with_train_allowlist(tmp_path):
    from llm_lab.train.cache import verify_cache, write_cache

    roots = {name: tmp_path / name for name in ("base", "adiciones")}
    for root in roots.values():
        root.mkdir()
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE docs(id, origin, bytes, content_hash)")
        ids = []
        for i, (origin, root) in enumerate(roots.items(), start=1):
            identity = str(i) * 64
            content = bytes([100 + i]) * (520 if i == 1 else 47)
            (root / identity).write_bytes(content)
            db.execute("INSERT INTO docs VALUES (?,?,?,?)",
                       (identity, origin, len(content), sha256(content).hexdigest()))
            ids.append(identity)
        reader = Reader(db, roots)
        output = tmp_path / "synthetic-cache"
        manifest = write_cache(output, {
            "train": ((identity, list(reader.bytes_for(identity))) for identity in ids),
            "validation": [("separate-synthetic-row", [58, 59])],
        }, vocab_size=16384, kind="fixture", provenance={"source": "synthetic"})
        verify_cache(output)
        actual = manifest["splits"]["train"]
        assert (actual["documents"], actual["content_tokens"], actual["stored_tokens"], actual["transitions"]) == (2,567,571,569)
        assert not (output / "test.ids.bin").exists()
