"""Tokenizer-to-decoder contract, exercised with an authored text fixture."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from llm_lab.data.acquisition import sha256  # noqa: E402
from llm_lab.model import Decoder, DecoderConfig  # noqa: E402
from llm_lab.model.tokenizer_contract import load_tokenizer  # noqa: E402
from llm_lab.tokenizer.core import SCHEMA_VERSION, ByteLevelBPE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = [
    "A small authored sentence for the model contract. 😀\n",
    "Una frase propia y breve: el niño pidió café <|eos|> literal.",
]


@pytest.fixture
def artifact(tmp_path):
    tokenizer = ByteLevelBPE.fit(FIXTURE * 4, 300)
    tokenizer.save(tmp_path / "tokenizer.json")
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer_sha256": sha256(tmp_path / "tokenizer.json"),
        "signature": tokenizer.signatures,
        "vocab_size": tokenizer.vocab_size,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    config = replace(
        DecoderConfig.from_json(ROOT / "configs" / "model" / "gen00.json"),
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        layers=1,
        d_ff=48,
        max_context=128,
        tokenizer_sha256=metadata["tokenizer_sha256"],
    )
    return tmp_path, config


def test_fixture_text_flows_through_tokenizer_and_decoder(artifact):
    directory, config = artifact
    tokenizer, _ = load_tokenizer(config, directory)
    rows = [tokenizer.encode(text, boundaries=True) for text in FIXTURE]
    length = max(map(len, rows))
    batch = torch.tensor([row + [config.pad_id] * (length - len(row)) for row in rows])
    output = Decoder(config).eval()(batch, compute_loss=True)
    assert output.logits.shape == (2, length, config.vocab_size)
    assert output.target_count.item() == sum(len(row) - 1 for row in rows)
    assert torch.isfinite(output.loss)
    assert [tokenizer.decode(row) for row in rows] == FIXTURE


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"tokenizer_sha256": "0" * 64}, "SHA-256"),
        ({"vocab_size": 301}, "vocabulary"),
        ({"pad_id": 3, "reserved_id": 0}, "control"),
    ],
)
def test_contract_rejects_disagreement(artifact, changes, message):
    directory, config = artifact
    with pytest.raises(ValueError, match=message):
        load_tokenizer(replace(config, **changes), directory)
