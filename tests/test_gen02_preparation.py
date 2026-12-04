import gzip
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llm_lab.data.v2.exposure_budget import plan
from llm_lab.data.v2.gen02_intake import authorize_extension, docs, verify_archive
from llm_lab.data.v2.gen02_sources import ARXIV_LABEL, arxiv_papers, wikimedia
from llm_lab.evaluation.scoring import bits_per_byte
from llm_lab.train.authorization import require_corpus_authorization
from llm_lab.train.config import Schedule

ROOT = Path(__file__).resolve().parents[1]


def test_exposure_budget_is_exact_and_conservative():
    rows = [
        dict(language=lang, domain=domain, reference_tokens=count, source=source)
        for lang, domain, count, source in (
            ("en", "prose", 3, "a"),
            ("en", "prose", 4, "b"),
            ("en", "encyclopedia", 50, "c"),
            ("es", "prose", 2, "a"),
            ("es", "encyclopedia", 50, "c"),
        )
    ]
    result = plan(rows, Fraction(11, 20))
    assert result == plan(reversed(rows), Fraction(11, 20))
    assert result["processed_tokens"] == 40
    assert result["languages"]["en"]["processed_tokens"] == 22
    assert result["languages"]["es"]["processed_tokens"] == 18
    assert sum(cell["processed_tokens"] for cell in result["cells"]) == 40
    assert all(cell["exposure_slack_tokens"] >= 0 for cell in result["cells"])
    assert sum(result["languages"][lang]["encyclopedia_slack_tokens"] for lang in ("en", "es")) == 0


def test_schedule_preserves_cosine_and_defines_wsd_boundaries():
    original = Schedule(2, 10, 0.1)
    assert original.lr(0, 1.0) == 0.5
    assert original.lr(6, 1.0) == pytest.approx(0.55)
    assert original.lr(11, 1.0) == pytest.approx(0.1)
    wsd = Schedule(2, 10, 0.0, stage_start=5, start_lr=0.05, kind="wsd", decay_steps=2)
    assert [wsd.lr(i, 1.0) for i in (5, 7, 13, 14, 15)] == [0.05, 1.0, 1.0, 0.5, 0.0]
    assert Schedule(0, 10, 0.0, kind="constant").lr(100, 1.0) == 1.0


def test_receipt_is_bound_to_approved_dataset_and_action():
    slots = json.loads((ROOT / "configs/train/corpus-authorizations.json").read_text())
    record = slots["authorizations"][0]
    receipt = hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    require_corpus_authorization(
        {"kind": "corpus", "provenance": {"dataset_id": "DATASET-0001"}}, receipt
    )
    with pytest.raises(ValueError, match="not authorized"):
        require_corpus_authorization(
            {"kind": "corpus", "provenance": {"dataset_id": "DATASET-0003"}}, receipt
        )


def test_bpb_uses_text_bytes_not_token_count():
    assert bits_per_byte(8 * math.log(2), len("día".encode())) == pytest.approx(2.0)
    assert bits_per_byte(2 * 4 * math.log(2), 4) == bits_per_byte(8 * math.log(2), 4)
    with pytest.raises(ValueError):
        bits_per_byte(float("nan"), 4)


def test_jsonl_rights_and_hash_fail_closed(tmp_path):
    path = tmp_path / "data.gz"
    doc = {
        "url": "https://example.org/chapter",
        "text": "Fixture only.",
        "language": "es",
        "license": "CC-BY-4.0",
        "proof": ["https://example.org/license"],
        "attribution": "Fixture author",
        "aliases": ["fixture:1"],
    }
    shard = {
        "source": "fixture",
        "revision": "1",
        "origin_hosts": ["example.org"],
        "locale": "es",
        "license": "CC-BY-4.0",
        "rights_evidence": "https://example.org/rights",
        "max_expanded_bytes": 4096,
    }
    path.write_bytes(gzip.compress(json.dumps(doc).encode() + b"\n"))
    pinned = {**shard, "size": path.stat().st_size, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256"):
        verify_archive(path, pinned)
    assert next(docs(path, shard))["revision"] == "1"
    with pytest.raises(ValueError, match="license"):
        list(docs(path, {**shard, "license": "CC0-1.0"}))


def test_bulk_sources_select_legal_language_and_origin(tmp_path):
    parquet = tmp_path / "wiki.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["1", "2"],
                "url": ["https://es.wikipedia.org/wiki/A", "https://example.org/B"],
                "text": ["Uno", "Dos"],
            }
        ),
        parquet,
    )
    shard = {"locale": "es", "revision": "pin", "origin_path": "fixture.parquet"}
    assert [doc["text"] for doc in wikimedia(parquet, shard)] == ["Uno"]
    article = {
        "id": "2406.16906",
        "source": "arxiv-papers",
        "text": "Dummy paper",
        "metadata": {
            "authors": "A",
            "url": "https://arxiv.org/abs/2406.16906",
            "license": ARXIV_LABEL,
        },
    }
    shard = {
        "revision": "pin",
        "url": "https://example.org/data",
        "rights_evidence": "https://example.org",
    }
    assert len(list(arxiv_papers([article], shard))) == 1
    article["metadata"]["license"] = "CC-BY-NC-4.0"
    assert list(arxiv_papers([article], shard)) == []


def test_extension_cannot_replace_prior_sources(tmp_path):
    from llm_lab.data.v2.g12_catalog import Catalog

    catalog = Catalog(tmp_path)
    prior = json.loads((ROOT / "configs/data/gen02-intake.json").read_text())
    proposed = json.loads((ROOT / "configs/data/gen02-intake-tranche-02.json").read_text())
    catalog.set_meta("active_manifest", {"digest": proposed["predecessor"], "plan": prior})
    catalog.set_meta("cursor:fixture", 3)
    proposed["shards"][0]["size"] -= 1
    with pytest.raises(ValueError, match="preserve"):
        authorize_extension(catalog, tmp_path, proposed, "draft")
    assert catalog.meta("cursor:fixture") == 3


def test_candidate_sampling_plan_is_stable_and_restarts_by_index(tmp_path):
    from collections import Counter

    import numpy as np

    from llm_lab.data.v2.sampling_plan import Document, interleave, write_index

    cells = {
        lang: [Document(str(i), (i,), 10) for i in range(offset, offset + 60)]
        for lang, offset in (("en", 0), ("es", 60))
    }
    short = tmp_path / "a.bin"
    again = tmp_path / "b.bin"
    targets = {"en": 1950, "es": 1950}
    left = write_index(short, cells, targets, b"test seed")
    right = write_index(again, dict(reversed(list(cells.items()))), targets, b"test seed")
    assert left == right
    whole = list(np.memmap(short, dtype="<u8", mode="r"))
    resumed = np.memmap(again, dtype="<u8", mode="r")
    for cursor in np.random.default_rng(14).integers(0, len(whole), 1000):
        assert whole[cursor:] == list(resumed[cursor:])
    assert max(Counter(whole).values()) == 4
    assert sum(index < 60 for index in whole) == 195
    assert len(list(interleave(cells, {"en": 2400, "es": 2400}, b"seed"))) == 480


def test_causal_padding_preserves_valid_logits_and_gradients():
    import torch

    from llm_lab.model import Decoder, DecoderConfig

    config = DecoderConfig.from_json(ROOT / "configs/model/gen00.json")
    reference = Decoder(config).eval()
    candidate = Decoder(config, causal_padding=True).eval()
    ids = torch.tensor([[1, 6, 2, 0, 0], [1, 23, 11, 54, 2]])
    expected = reference(ids, compute_loss=True)
    actual = candidate(ids, compute_loss=True)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-5)
    expected.loss.backward()
    actual.loss.backward()
    gradient_cosine = torch.nn.functional.cosine_similarity(
        actual.logits.new_tensor([p.grad.norm().item() for p in candidate.parameters()]),
        expected.logits.new_tensor([p.grad.norm().item() for p in reference.parameters()]),
        dim=0,
    )
    assert gradient_cosine.item() >= 0.999


@pytest.mark.parametrize(
    "reason",
    (
        "stop_request",
        "thermal_limit",
        "non_finite_eval_loss",
        "non_finite_gradients",
        "sustained_validation_deterioration",
        "supervisor_identity",
        "supervisor_deadline",
        "optimizer_state_error",
        "checksum_mismatch",
        "protocol_error",
        "resource_limit",
        "checkpoint_missed",
        "no_space",
        "slow_throughput",
        "unknown",
    ),
)
def test_retry_never_automatically_resumes_terminal_reasons(reason):
    from llm_lab.train.recovery_policy import decide_retry

    decision = decide_retry(
        reason, [], 100, telemetry_fresh=True, checkpoint_verified=True, remaining_s=1000
    )
    assert decision == (None, "terminal_stop_reason")


@pytest.mark.parametrize(
    ("attempts", "fresh", "verified", "seconds", "expected"),
    (
        ([], True, True, 100, (30, "recoverable")),
        ([10, 20], True, True, 1000, (120, "recoverable")),
        ([1, 2, 3], True, True, 100, (None, "window_retry_limit")),
        (list(range(12)), True, True, 100, (None, "run_retry_limit")),
        ([], True, True, 30, (None, "budget_exhausted")),
        ([], False, True, 100, (None, "stale_telemetry")),
        ([], True, False, 100, (None, "unverified_checkpoint")),
        ([101], True, True, 100, (None, "invalid_retry_clock")),
    ),
)
def test_retry_enforces_checkpoint_sensors_time_and_budget(
    attempts, fresh, verified, seconds, expected
):
    from llm_lab.train.recovery_policy import decide_retry

    assert (
        decide_retry(
            "telemetry_unavailable",
            attempts,
            100,
            telemetry_fresh=fresh,
            checkpoint_verified=verified,
            remaining_s=seconds,
        )
        == expected
    )


def test_rotation_pointer_fails_closed_if_missing_or_outside_its_directory(tmp_path):
    from llm_lab.train.control import Thermal, resolve_telemetry

    pointer = tmp_path / "active.pointer"
    assert Thermal(pointer, 80, True, 6).check() == ("telemetry_unavailable", None)
    pointer.write_text("../gpu.csv")
    assert resolve_telemetry(pointer) is None
    pointer.write_text("sampler-1/gpu.csv")
    assert resolve_telemetry(pointer) == tmp_path / "sampler-1/gpu.csv"


def test_page_props_reader_uses_qids_without_executing_sql(tmp_path):
    from llm_lab.data.v2.wikimedia_qids import qid_rows

    archive = tmp_path / "page_props.sql.gz"
    archive.write_bytes(
        gzip.compress(
            b"DROP TABLE page_props;\n"
            b"INSERT INTO `page_props` VALUES (25,'displaytitle','ignored',NULL),"
            b"(25,'wikibase_item','Q5',NULL),(42,'wikibase_item','Q42',1);\n"
        )
    )
    assert list(qid_rows(archive, 1024)) == [(25, "Q5"), (42, "Q42")]
    with pytest.raises(ValueError, match="limit"):
        list(qid_rows(archive, 4))


@pytest.mark.parametrize("stop", [None, "request", "signal"])
def test_intake_lifecycle_keeps_cursor_and_distinguishes_reason(tmp_path, monkeypatch, stop):
    import signal
    import sqlite3

    from tokenizers import Tokenizer
    from tokenizers.models import BPE

    from llm_lab.data.v2 import gen02_intake as intake

    lab = tmp_path / "lab"
    tokenizer = lab / "artifacts/train/GEN01-NIGHT/tokenizer/tokenizer.json"
    tokenizer.parent.mkdir(parents=True)
    Tokenizer(BPE({"[UNK]": 0}, [], unk_token="[UNK]")).save(str(tokenizer))
    payload = tmp_path / "one.gz"
    doc = {
        "url": "https://example.org/book",
        "text": (
            "The children visited the library near the river. The teacher explained that "
            "the books had been collected over many years by people in the town. "
        )
        * 9,
        "language": "en",
        "domain": "education",
        "license": "CC-BY-4.0",
        "proof": ["https://example.org/license"],
        "attribution": "Fixture author",
        "aliases": ["fixture:book"],
    }
    payload.write_bytes(gzip.compress((json.dumps(doc) + "\n").encode()))
    shard = {
        "source": "fixture",
        "revision": "r1",
        "origin_hosts": ["example.org"],
        "locale": "en",
        "license": "CC-BY-4.0",
        "rights_evidence": "https://example.org/license",
        "url": "https://example.org/archive.gz",
        "max_expanded_bytes": 4096,
        "size": payload.stat().st_size,
        "sha256": intake.sha(payload),
    }
    config = json.loads((ROOT / "configs/data/gen02-intake.json").read_text())
    config.update(
        shards=[shard],
        tokenizer_sha256=intake.sha(tokenizer),
        budget={"transfer_bytes": 1_000_000, "working_bytes": 1_000_000, "free_floor_bytes": 1},
        metadata_reserve_bytes=0,
    )
    working = tmp_path / "isolated"
    handlers = {}
    monkeypatch.setattr(intake, "LAB", lab)
    monkeypatch.setattr(intake, "physical_disk", lambda: 1_000_000_000)
    monkeypatch.setattr(intake, "seed_protected", lambda *args: None)
    monkeypatch.setattr(intake, "reuse_train", lambda *args: None)
    monkeypatch.setattr(
        signal, "signal", lambda signum, handler: handlers.update({signum: handler})
    )

    def fetch(*args, **kwargs):
        if stop == "signal":
            handlers[signal.SIGHUP](signal.SIGHUP, None)
        if stop == "request":
            (working / "stop.request").touch()
        return payload

    monkeypatch.setattr(intake.Ledger, "fetch", fetch)
    intake.work(config, "fixture", working)
    status = json.loads((working / "status.json").read_text())
    with sqlite3.connect(working / "catalog.sqlite") as db:
        if stop is None:
            assert status["state"] == "manifest_exhausted"
            assert db.execute("SELECT count(*) FROM documents").fetchone() == (1,)
            assert db.execute(
                "SELECT value FROM meta WHERE key = ?", ("cursor:" + shard["sha256"],)
            ).fetchone() == ("1",)
        else:
            assert status["state"] == "stopped"
            assert status["reason"] == ("Received SIGHUP" if stop == "signal" else "Stop requested")
            assert db.execute("SELECT count(*) FROM documents").fetchone() == (0,)


def test_natural_closure_backup_preserves_catalog_and_ledger(tmp_path, monkeypatch):
    import runpy
    import sqlite3

    script = runpy.run_path(str(ROOT / "scripts/linux/gen02_wait_for_catalog.py"))
    capture = script["capture"]
    active = tmp_path / "active"
    ledger = active / "transfer" / "transfer.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text('{"limit":80000000000,"attempts":[{"charged":2}]}')
    dbpath = active / "catalog.sqlite"
    with sqlite3.connect(dbpath) as db:
        db.execute("CREATE TABLE meta (key TEXT, value TEXT)")
        db.executemany(
            "INSERT INTO meta VALUES (?,?)",
            [
                ("cursor:example", "123"),
                (
                    "active_manifest",
                    json.dumps(
                        {
                            "digest": "expected",
                            "plan": {
                                "budget": {"working_bytes": 1_000_000_000, "free_floor_bytes": 1}
                            },
                        }
                    ),
                ),
            ],
        )
    original = hashlib.sha256(dbpath.read_bytes()).hexdigest()
    monkeypatch.setitem(capture.__globals__, "ROOT", active)
    monkeypatch.setitem(capture.__globals__, "physical_disk", lambda: 2_000_000_000)
    output = tmp_path / "backup"
    output.mkdir()
    capture(
        output,
        "expected",
        {"state": "manifest_exhausted", "plan_sha256": "expected", "updated_utc": "range"},
    )
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["cursors"] == [["cursor:example", "123"]]
    assert (output / "transfer.json").read_bytes() == ledger.read_bytes()
    assert hashlib.sha256(dbpath.read_bytes()).hexdigest() == original
