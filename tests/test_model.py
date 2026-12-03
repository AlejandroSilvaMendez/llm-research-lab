"""CPU FP32 correctness of the GEN-00 decoder, using synthetic data only."""

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from llm_lab.model import Decoder, DecoderConfig  # noqa: E402
from llm_lab.model.decoder import apply_rope  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "model" / "gen00.json"
GEN00 = DecoderConfig.from_json(CONFIG_PATH)
SMALL = replace(GEN00, vocab_size=97, d_model=32, layers=2, heads=4, d_ff=48, max_context=24)
PAD, BOS, EOS, RESERVED = 0, 1, 2, 3


def tokens(batch=2, length=10, vocab=SMALL.vocab_size, seed=7):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab, (batch, length), generator=generator)
    ids[:, 0] = BOS
    return ids


@pytest.fixture(scope="module")
def model():
    return Decoder(SMALL).eval()


def test_gen00_parameter_count_and_real_weight_tying():
    decoder = Decoder(GEN00)
    unique = sum(parameter.numel() for parameter in decoder.parameters())
    assert unique == GEN00.parameter_count == 6_917_376
    assert all(parameter.requires_grad for parameter in decoder.parameters())
    assert 5_000_000 <= unique <= 10_000_000
    assert decoder.output_weight is decoder.embedding.weight
    assert list(decoder.state_dict()).count("embedding.weight") == 1
    assert not any(name.endswith("bias") for name, _ in decoder.named_parameters())
    assert not any("rope" in name for name, _ in decoder.named_parameters())
    assert not any("rope" in name for name in decoder.state_dict())


@pytest.mark.parametrize("batch,length", [(1, 1), (2, 7), (3, SMALL.max_context)])
def test_output_shapes_and_dtypes(model, batch, length):
    output = model(tokens(batch, length), compute_loss=True)
    assert output.logits.shape == (batch, length, SMALL.vocab_size)
    assert output.logits.dtype == torch.float32
    assert output.loss.shape == () and output.loss.dtype == torch.float32
    assert output.target_count.item() == batch * (length - 1)
    assert torch.isfinite(output.logits).all() and torch.isfinite(output.loss)


def test_loss_is_optional(model):
    output = model(tokens())
    assert output.loss is None and output.target_count is None


def test_causality_over_every_prefix(model):
    ids = tokens(length=12)
    base = model(ids).logits
    for cut in range(1, 12):
        changed = ids.clone()
        changed[:, cut:] = tokens(length=12, seed=100 + cut)[:, cut:].clamp_min(4)
        other = model(changed).logits
        torch.testing.assert_close(other[:, :cut], base[:, :cut], rtol=0, atol=1e-6)
        assert not torch.allclose(other[:, cut:], base[:, cut:])
        torch.testing.assert_close(model(ids[:, :cut]).logits, base[:, :cut], rtol=0, atol=1e-5)


def test_no_gradient_flows_from_future_embeddings(model):
    ids = tokens(batch=1, length=8)
    captured = []

    def keep(_module, _inputs, output):
        output.retain_grad()
        captured.append(output)

    handle = model.embedding.register_forward_hook(keep)
    try:
        model(ids).logits[:, 3].square().sum().backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    gradient = captured[0].grad[0]
    assert torch.count_nonzero(gradient[4:]) == 0
    assert torch.count_nonzero(gradient[:4]) > 0


def test_attention_matches_manual_reference(model):
    attention = model.blocks[0].attention
    hidden = torch.randn(2, 6, SMALL.d_model, generator=torch.Generator().manual_seed(1))
    cos, sin = model.rope_cos[:6], model.rope_sin[:6]
    projected = attention.qkv(hidden).view(2, 6, 3, SMALL.heads, SMALL.head_dim)
    query, key, value = (projected[:, :, index].transpose(1, 2) for index in range(3))
    query, key = apply_rope(query, cos, sin), apply_rope(key, cos, sin)
    scores = query @ key.transpose(-2, -1) / math.sqrt(SMALL.head_dim)
    scores = scores.masked_fill(~torch.ones(6, 6, dtype=torch.bool).tril(), float("-inf"))
    expected = attention.out((scores.softmax(-1) @ value).transpose(1, 2).reshape(2, 6, -1))
    torch.testing.assert_close(attention(hidden, cos, sin, None), expected, rtol=0, atol=1e-6)


def test_padding_matches_unpadded_rows(model):
    full = tokens(batch=1, length=9)
    short = tokens(batch=1, length=5, seed=11)
    batch = torch.full((2, 9), PAD)
    batch[0] = full[0]
    batch[1, :5] = short[0]
    logits = model(batch).logits
    torch.testing.assert_close(logits[0], model(full).logits[0], rtol=0, atol=1e-5)
    torch.testing.assert_close(logits[1, :5], model(short).logits[0], rtol=0, atol=1e-5)
    assert torch.count_nonzero(logits[1, 5:]) == 0


def test_all_padding_rows_stay_finite_with_gradients():
    decoder = Decoder(SMALL)
    batch = torch.full((2, 6), PAD)
    batch[0] = tokens(batch=1, length=6)[0]
    output = decoder(batch, compute_loss=True)
    output.loss.backward()
    assert torch.isfinite(output.logits).all()
    assert torch.count_nonzero(output.logits[1]) == 0
    assert all(torch.isfinite(p.grad).all() for p in decoder.parameters())

    empty = decoder(torch.full((2, 6), PAD), compute_loss=True)
    assert empty.target_count.item() == 0 and empty.loss.item() == 0
    decoder.zero_grad(set_to_none=True)
    empty.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in decoder.parameters() if p.grad is not None)


def reference_loss(logits, ids):
    total, count = 0.0, 0
    log_probabilities = logits.double().log_softmax(-1)
    for row in range(ids.shape[0]):
        for position in range(ids.shape[1] - 1):
            target = ids[row, position + 1].item()
            if target != PAD:
                total -= log_probabilities[row, position, target].item()
                count += 1
    return total / count, count


def test_loss_shifts_once_and_excludes_padding_targets(model):
    batch = torch.tensor([[BOS, 10, 11, 12, EOS], [BOS, 20, EOS, PAD, PAD]])
    output = model(batch, compute_loss=True)
    expected, count = reference_loss(output.logits, batch)
    assert count == output.target_count.item() == 6  # EOS is a target, BOS and PAD are not.
    assert output.loss.item() == pytest.approx(expected, abs=1e-5)


def test_length_one_has_zero_targets(model):
    output = model(torch.tensor([[BOS]]), compute_loss=True)
    assert output.target_count.item() == 0 and output.loss.item() == 0


@pytest.mark.parametrize(
    "row,message",
    [
        ([BOS, 10, SMALL.vocab_size], "outside"),
        ([BOS, 10, -1], "outside"),
        ([BOS, RESERVED, 10], "Reserved"),
        ([BOS, 10, BOS], "document"),
        ([BOS, EOS, 10], "document"),
        ([BOS, EOS, BOS], "document"),
        ([PAD, 10, 11], "trailing"),
        ([BOS, PAD, 10], "trailing"),
    ],
)
def test_input_contract_rejects_bad_rows(model, row, message):
    with pytest.raises(ValueError, match=message):
        model(torch.tensor([row]))


def test_input_contract_accepts_boundary_forms(model):
    rows = [[BOS, 10, EOS, PAD], [10, 11, 12, 13], [10, EOS, PAD, PAD]]
    assert torch.isfinite(model(torch.tensor(rows)).logits).all()


@pytest.mark.parametrize(
    "ids",
    [
        torch.tensor([BOS, 10]),
        torch.zeros((0, 3), dtype=torch.long),
        torch.zeros((1, 0), dtype=torch.long),
        torch.ones((1, 3), dtype=torch.int32),
        torch.ones((1, SMALL.max_context + 1), dtype=torch.long) * 10,
    ],
)
def test_input_shape_dtype_and_context_limits(model, ids):
    with pytest.raises(ValueError):
        model(ids)


@pytest.mark.parametrize("offset", [-1, 1.0, SMALL.max_context - 3])
def test_position_offset_limits(model, offset):
    with pytest.raises(ValueError, match="context"):
        model(tokens(length=4), position_offset=offset)


def test_rope_matches_complex_rotation_and_preserves_norm(model):
    width = SMALL.head_dim
    values = torch.randn(1, 1, SMALL.max_context, width, generator=torch.Generator().manual_seed(2))
    rotated = apply_rope(values, model.rope_cos, model.rope_sin)
    positions = torch.arange(SMALL.max_context, dtype=torch.float64)[:, None]
    exponent = torch.arange(0, width, 2, dtype=torch.float64) / width
    angles = positions * SMALL.rope_theta ** (-exponent)
    pairs = torch.view_as_complex(values.double().reshape(1, 1, SMALL.max_context, -1, 2))
    expected = torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)
    torch.testing.assert_close(rotated.double(), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rotated.norm(dim=-1), values.norm(dim=-1))
    torch.testing.assert_close(rotated[..., 0, :], values[..., 0, :])
    assert apply_rope(values.bfloat16(), model.rope_cos, model.rope_sin).dtype == torch.bfloat16


def test_rope_positions_are_relative_and_order_sensitive(model):
    ids = tokens(batch=1, length=8)
    base = model(ids).logits
    shifted = model(ids, position_offset=SMALL.max_context - 8).logits
    torch.testing.assert_close(shifted, base, rtol=0, atol=1e-5)
    swapped = ids.clone()
    swapped[0, [1, 2]] = swapped[0, [2, 1]]
    assert not torch.allclose(model(swapped).logits[0, -1], base[0, -1])


def test_gradients_are_finite_and_adamw_updates_every_parameter():
    decoder = Decoder(SMALL)
    before = {name: value.detach().clone() for name, value in decoder.named_parameters()}
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-3, foreach=False)
    batch = tokens(batch=4, length=12)
    batch[:, -1] = EOS
    first = decoder(batch, compute_loss=True).loss
    first.backward()
    for name, parameter in decoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert torch.count_nonzero(parameter.grad) > 0, name
    optimizer.step()
    for name, parameter in decoder.named_parameters():
        assert not torch.equal(parameter, before[name]), name
    assert decoder.output_weight is decoder.embedding.weight
    assert decoder(batch, compute_loss=True).loss < first


def test_initialization_is_reproducible_and_leaves_global_rng_alone():
    torch.manual_seed(5)
    state = torch.get_rng_state()
    first = Decoder(SMALL)
    assert torch.equal(torch.get_rng_state(), state)
    torch.manual_seed(999)
    second = Decoder(SMALL)
    different = Decoder(replace(SMALL, seed=SMALL.seed + 1))
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name]), name
    assert not torch.equal(first.embedding.weight, different.embedding.weight)


def test_initialization_statistics():
    decoder = Decoder(GEN00)
    assert torch.count_nonzero(decoder.embedding.weight[PAD]) == 0
    assert decoder.embedding.weight[4:].std().item() == pytest.approx(GEN00.init_std, rel=0.02)
    residual = GEN00.init_std / math.sqrt(2 * GEN00.layers)
    for block in decoder.blocks:
        assert block.attention.qkv.weight.std().item() == pytest.approx(GEN00.init_std, rel=0.02)
        assert block.attention.out.weight.std().item() == pytest.approx(residual, rel=0.02)
        assert block.feedforward.down.weight.std().item() == pytest.approx(residual, rel=0.02)
        assert torch.equal(block.attention_norm.weight, torch.ones(GEN00.d_model))
    ids = tokens(batch=2, length=32, vocab=GEN00.vocab_size)
    with torch.no_grad():
        loss = decoder.eval()(ids, compute_loss=True).loss.item()
    assert loss == pytest.approx(math.log(GEN00.vocab_size), rel=0.1)


def test_state_dict_round_trip(tmp_path):
    source = Decoder(SMALL).eval()
    target = Decoder(replace(SMALL, seed=SMALL.seed + 1)).eval()
    path = tmp_path / "state.pt"
    torch.save(source.state_dict(), path)
    target.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    assert target.output_weight is target.embedding.weight
    ids = tokens()
    torch.testing.assert_close(target(ids).logits, source(ids).logits, rtol=0, atol=0)


def test_dtype_selection():
    decoder = Decoder(SMALL, dtype=torch.float64)
    assert all(p.dtype == torch.float64 for p in decoder.parameters())
    assert decoder(tokens()).logits.dtype == torch.float64
    assert decoder.rope_cos.dtype == torch.float32
    with pytest.raises(ValueError, match="floating"):
        Decoder(SMALL, dtype=torch.int64)


def test_dropout_is_active_in_training_and_off_in_eval():
    decoder = Decoder(replace(SMALL, dropout=0.5))
    ids = tokens()
    torch.manual_seed(1)
    assert not torch.equal(decoder.train()(ids).logits, decoder(ids).logits)
    decoder.eval()
    torch.testing.assert_close(decoder(ids).logits, decoder(ids).logits, rtol=0, atol=0)
    torch.testing.assert_close(
        decoder(ids).logits, Decoder(SMALL).eval()(ids).logits, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"vocab_size": 0},
        {"d_model": 30},
        {"d_model": 36},
        {"layers": 1.5},
        {"heads": True},
        {"d_ff": -1},
        {"max_context": 0},
        {"pad_id": 1},
        {"eos_id": SMALL.vocab_size},
        {"dropout": 1.0},
        {"dropout": float("nan")},
        {"rope_theta": 0},
        {"rms_epsilon": 0},
        {"init_std": float("inf")},
        {"seed": -1},
        {"tokenizer_sha256": "abc"},
    ],
)
def test_invalid_configuration_is_rejected(changes):
    with pytest.raises(ValueError):
        replace(SMALL, **changes)


def test_configuration_file_rejects_unknown_keys(tmp_path):
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**data, "unexpected": 1}), encoding="utf-8")
    with pytest.raises(TypeError):
        DecoderConfig.from_json(path)


def test_gen00_matches_published_tokenizer_selection():
    report = ROOT / "docs" / "reports" / "tokenizer" / "phase-03-results.json"
    assert GEN00.tokenizer_sha256 in report.read_text(encoding="utf-8")
    assert (GEN00.vocab_size, GEN00.pad_id, GEN00.bos_id, GEN00.eos_id, GEN00.reserved_id) == (
        8192,
        PAD,
        BOS,
        EOS,
        RESERVED,
    )


ISOLATION_PROBE = """
import sys
from pathlib import Path
import torch
opened = []
sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event == "open" else None)
from llm_lab.model import Decoder, DecoderConfig
config = DecoderConfig.from_json(Path(sys.argv[1]))
Decoder(config)(torch.tensor([[1, 10, 2]]), compute_loss=True)
bad = [p for p in opened if "datasets" in p or p.endswith((".parquet", ".arrow", ".sqlite"))]
assert not bad, bad
assert not any(name.startswith(("llm_lab.data", "llm_lab.tokenizer")) for name in sys.modules)
"""


def test_decoder_never_touches_datasets_or_test_split():
    environment = {"PYTHONPATH": ":".join(sys.path)}
    import os

    result = subprocess.run(
        [sys.executable, "-c", ISOLATION_PROBE, str(CONFIG_PATH)],
        env={**os.environ, **environment},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
