"""Pretraining engine: fragments, batching, accumulation, checkpoints and process control."""

import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from llm_lab.model import Decoder, DecoderConfig  # noqa: E402
from llm_lab.train import checkpoint  # noqa: E402
from llm_lab.train.__main__ import main, require_corpus_authorization  # noqa: E402
from llm_lab.train.batching import (  # noqa: E402
    FragmentSet,
    Sampler,
    epoch_plan,
    evaluation_plan,
    padding_statistics,
)
from llm_lab.train.cache import BOS, EOS, PAD, build_fixture, verify_cache, write_cache  # noqa: E402
from llm_lab.train.config import TrainConfig  # noqa: E402
from llm_lab.train.control import RunDirectory, Thermal  # noqa: E402
from llm_lab.train.engine import (  # noqa: E402
    Trainer,
    TrainingAbort,
    accumulated_backward,
    parameter_groups,
    perplexity,
    select_device,
)

ROOT = Path(__file__).resolve().parents[1]
GEN00 = DecoderConfig.from_json(ROOT / "configs" / "model" / "gen00.json")
SMALL = replace(
    GEN00, vocab_size=97, d_model=32, layers=2, heads=4, d_ff=48, max_context=16, dropout=0.1
)


def make_config(**changes):
    data = {
        "schema_version": 1,
        "name": "test",
        "model_config": "unused",
        "seed": 11,
        "precision": "fp32",
        "microbatch": 3,
        "accumulation": 2,
        "grad_clip": 1.0,
        "optimizer": {"lr": 3e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1},
        "schedule": {"warmup_steps": 3, "total_steps": 40, "min_lr": 1e-4},
        "batching": {"pool_batches": 4, "pad_multiple": 4},
        "limits": {"max_steps": 14, "max_input_tokens": None, "max_seconds": None},
        "intervals": {
            "log_every": 1,
            "eval_every": 4,
            "eval_batches": 3,
            "checkpoint_every": 5,
            "keep_last": 3,
        },
        "safety": {
            "vram_limit_gib": 4,
            "min_free_disk_gib": 0,
            "max_gpu_c": 80,
            "require_telemetry": False,
            "telemetry_stale_s": 30,
        },
    }
    for key, value in changes.items():
        if isinstance(value, dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return TrainConfig.from_dict(data)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    path = tmp_path_factory.mktemp("tokens") / "fixture"
    build_fixture(path, seed=5, train=30, validation=8, vocab_size=SMALL.vocab_size, mean=20)
    return path


def trainer_for(path, cache, config, **options):
    path.mkdir(parents=True, exist_ok=True)
    return Trainer(RunDirectory(path), config, cache, "cpu", model_config=SMALL, **options)


def events(path, kind):
    lines = (path / "events.jsonl").read_text().splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == kind]


def write_documents(path, lengths, vocab=97):
    def rows(prefix, sizes):
        for index, size in enumerate(sizes):
            yield f"{prefix}{index}", [4 + (index * 13 + i) % (vocab - 4) for i in range(size)]

    return write_cache(
        path,
        {"train": rows("t", lengths), "validation": rows("v", [5, 9])},
        vocab_size=vocab,
        kind="fixture",
        provenance={},
    )


def transition_pairs(fragments):
    pairs = []
    for index in range(len(fragments)):
        row = fragments.row(index)
        start = int(fragments.starts[index])
        pairs += [(start + i, int(row[i]), int(row[i + 1])) for i in range(len(row) - 1)]
    return pairs


@pytest.mark.parametrize("context", [2, 3, 8, 9])
def test_every_transition_is_a_target_exactly_once(tmp_path, context):
    # Content lengths cover short documents and exact multiples of the stride.
    lengths = [*range(1, 40), max(1, 2 * context - 3), max(1, 3 * context - 4), 200]
    manifest = write_documents(tmp_path / "c", lengths)
    fragments = FragmentSet(tmp_path / "c", "train", context)
    stream = np.fromfile(tmp_path / "c" / "train.ids.bin", dtype="<u2")
    expected = [
        (i, int(stream[i]), int(stream[i + 1]))
        for i in range(len(stream) - 1)
        if stream[i] != EOS
    ]
    assert sorted(transition_pairs(fragments)) == expected
    assert fragments.transitions == sum(n + 1 for n in lengths)
    assert fragments.transitions == manifest["splits"]["train"]["transitions"]
    assert len(fragments) == sum(math.ceil((n + 1) / (context - 1)) for n in lengths)
    for index in range(len(fragments)):
        row = fragments.row(index)
        assert 2 <= len(row) <= context
        assert BOS not in row[1:] and EOS not in row[:-1] and PAD not in row


@pytest.mark.parametrize("content,expected", [(1, [3]), (6, [8]), (7, [8, 2]), (13, [8, 8])])
def test_exact_boundary_fragments(tmp_path, content, expected):
    write_documents(tmp_path / "c", [content])
    fragments = FragmentSet(tmp_path / "c", "train", 8)
    assert fragments.lengths.tolist() == expected
    if len(expected) > 1:
        assert fragments.row(0)[-1] == fragments.row(1)[0]
    assert fragments.row(0)[0] == BOS and fragments.row(len(expected) - 1)[-1] == EOS


def test_collated_batches_respect_the_decoder_contract(cache):
    fragments = FragmentSet(cache, "train", SMALL.max_context)
    model = Decoder(SMALL).eval()
    for indices in epoch_plan(fragments.lengths, 5, 1, 0, 4)[:6]:
        batch = fragments.collate(indices, 6)
        assert batch.shape[1] <= SMALL.max_context
        assert batch.shape[1] >= fragments.lengths[indices].max()
        output = model(torch.from_numpy(batch), compute_loss=True)
        assert output.target_count.item() == fragments.targets(indices)


@pytest.mark.parametrize("pool", [0, 4])
def test_epoch_plans_are_reproducible_complete_and_distinct(cache, pool):
    fragments = FragmentSet(cache, "train", SMALL.max_context)
    first = epoch_plan(fragments.lengths, 4, 9, 0, pool)
    again = epoch_plan(fragments.lengths, 4, 9, 0, pool)
    other = epoch_plan(fragments.lengths, 4, 9, 1, pool)
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(np.concatenate(first), np.concatenate(other))
    assert sorted(np.concatenate(first).tolist()) == list(range(len(fragments)))
    assert len(first) == math.ceil(len(fragments) / 4)
    statistics = padding_statistics(fragments, first, 4)
    assert statistics["targets"] == fragments.transitions
    assert 0 <= statistics["padding_fraction"] < 1


def test_length_pooling_reduces_padding(cache):
    fragments = FragmentSet(cache, "train", SMALL.max_context)
    plain = padding_statistics(fragments, epoch_plan(fragments.lengths, 4, 9, 0, 0), 1)
    pooled = padding_statistics(fragments, epoch_plan(fragments.lengths, 4, 9, 0, 16), 1)
    assert pooled["padding_fraction"] < plain["padding_fraction"]
    assert pooled["targets"] == plain["targets"]


def test_sampler_cursor_resumes_across_epochs(cache):
    fragments = FragmentSet(cache, "train", SMALL.max_context)
    sampler = Sampler(fragments, 4, 3, 4)
    for _ in range(len(sampler.plan) + 2):
        sampler.next()
    state = sampler.state()
    assert state["epoch"] == 1 and state["cursor"] == 2
    resumed = Sampler(fragments, 4, 3, 4, state)
    for _ in range(len(sampler.plan) + 3):
        np.testing.assert_array_equal(sampler.next(), resumed.next())
    with pytest.raises(ValueError, match="plan"):
        Sampler(fragments, 4, 4, 4, state)


def test_validation_plan_is_fixed(cache):
    fragments = FragmentSet(cache, "validation", SMALL.max_context)
    a, b = (evaluation_plan(fragments, 2, 7, 3) for _ in range(2))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_test_split_cannot_be_read_or_written(tmp_path, cache):
    with pytest.raises(ValueError, match="reserved"):
        FragmentSet(cache, "test", 8)
    with pytest.raises(ValueError, match="reserved"):
        verify_cache(cache, ["test"])
    with pytest.raises(ValueError, match="train and validation"):
        write_cache(tmp_path / "x", {"test": []}, vocab_size=97, kind="fixture", provenance={})


@pytest.mark.parametrize("ids", [[], [4, BOS], [3], [97]])
def test_cache_rejects_control_and_foreign_ids(tmp_path, ids):
    with pytest.raises(ValueError):
        write_cache(
            tmp_path / "c",
            {"train": [("a", ids)], "validation": [("b", [5])]},
            vocab_size=97,
            kind="fixture",
            provenance={},
        )
    assert not list(tmp_path.iterdir())


def test_cache_is_reproducible_and_detects_damage(tmp_path):
    first = write_documents(tmp_path / "a", [3, 20])
    second = write_documents(tmp_path / "b", [3, 20])
    assert first["splits"] == second["splits"]
    with pytest.raises(ValueError, match="exists"):
        write_documents(tmp_path / "a", [3])
    target = tmp_path / "a" / "train.ids.bin"
    data = bytearray(target.read_bytes())
    data[3] ^= 1
    target.write_bytes(data)
    with pytest.raises(ValueError, match="integrity"):
        verify_cache(tmp_path / "a")
    (tmp_path / "b" / "COMPLETE").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        verify_cache(tmp_path / "b")


def gradients(model):
    return [p.grad.detach().clone() for p in model.parameters()]


def test_accumulation_equals_the_combined_batch():
    config = replace(SMALL, dropout=0)
    short = np.array([[BOS, 5, EOS, PAD, PAD, PAD, PAD, PAD]])
    long = np.array([[BOS, 6, 7, 8, 9, 10, 11, EOS], [12, 13, 14, 15, 16, 17, 18, 19]])
    combined = Decoder(config, dtype=torch.float64)
    output = combined(torch.from_numpy(np.concatenate([short, long])), compute_loss=True)
    output.loss.backward()
    expected = gradients(combined)

    split = Decoder(config, dtype=torch.float64)
    loss, targets = accumulated_backward(
        split, [(short, 2), (long, 14)], torch.device("cpu"), "fp32"
    )
    assert targets == output.target_count.item() == 16
    # The decoder computes its loss in FP32.
    assert loss == pytest.approx(output.loss.item(), abs=1e-6)
    for a, b in zip(gradients(split), expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)

    naive = Decoder(config, dtype=torch.float64)
    for ids in (short, long):
        (naive(torch.from_numpy(ids), compute_loss=True).loss / 2).backward()
    assert any(
        not torch.allclose(a, b, rtol=0, atol=1e-5)
        for a, b in zip(gradients(naive), expected, strict=True)
    )


def test_accumulation_rejects_wrong_target_counts():
    ids = np.array([[BOS, 5, EOS]])
    with pytest.raises(TrainingAbort, match="target_mismatch"):
        accumulated_backward(Decoder(SMALL), [(ids, 3)], torch.device("cpu"), "fp32")
    with pytest.raises(TrainingAbort, match="empty_step"):
        accumulated_backward(Decoder(SMALL), [(ids, 0)], torch.device("cpu"), "fp32")


def test_schedule_warmup_and_cosine_decay():
    schedule = make_config().schedule
    values = [schedule.lr(step, 3e-3) for step in range(60)]
    assert values[:3] == pytest.approx([1e-3, 2e-3, 3e-3])
    assert values[3] == pytest.approx(3e-3)
    assert all(a >= b for a, b in zip(values[3:], values[4:], strict=False))
    assert values[40] == pytest.approx(1e-4) and values[-1] == pytest.approx(1e-4)


def test_weight_decay_groups():
    model = Decoder(SMALL)
    decay, plain = parameter_groups(model, 0.1)
    assert all(p.ndim == 2 for p in decay["params"]) and plain["weight_decay"] == 0
    assert len(plain["params"]) == 2 * SMALL.layers + 1
    assert any(p is model.output_weight for p in decay["params"])
    total = sum(len(group["params"]) for group in (decay, plain))
    assert total == len(list(model.parameters()))


@pytest.mark.parametrize(
    "changes",
    [
        {"precision": "fp16"},
        {"microbatch": 0},
        {"accumulation": 1.5},
        {"grad_clip": 0},
        {"optimizer": {"lr": float("nan")}},
        {"schedule": {"warmup_steps": 40}},
        {"intervals": {"keep_last": 1}},
        {"safety": {"max_gpu_c": 120}},
    ],
)
def test_invalid_training_configuration(changes):
    with pytest.raises(ValueError):
        make_config(**changes)


def test_perplexity_is_protected_against_overflow():
    assert perplexity(1.0) == pytest.approx(math.e)
    assert perplexity(1000.0) is None and perplexity(float("nan")) is None


def test_gpu_request_never_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="refusing CPU fallback"):
        select_device("gpu", 4)


def final_state(path):
    directory, manifest, rejected = checkpoint.latest(path / "checkpoints")
    assert not rejected
    return torch.load(directory / "state.pt", weights_only=True), manifest


def assert_identical(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            if key not in ("train_seconds", "config"):
                assert_identical(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_identical(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


def test_interrupted_cpu_run_matches_continuous_run_exactly(tmp_path, cache):
    config = make_config()
    continuous = trainer_for(tmp_path / "continuous", cache, config)
    assert continuous.fit(resume=False) == "max_steps"
    first = trainer_for(tmp_path / "split", cache, config.with_limits(max_steps=6))
    first.fit(resume=False)
    torch.manual_seed(999)  # Resumption must not depend on ambient RNG state.
    second = trainer_for(tmp_path / "split", cache, config)
    second.fit(resume=True)
    expected, _ = final_state(tmp_path / "continuous")
    actual, manifest = final_state(tmp_path / "split")
    assert manifest["step"] == 14
    assert actual["sampler"]["epoch"] >= 1, "the comparison should cross an epoch boundary"
    assert_identical(expected, actual)
    keys = ("step", "loss", "grad_norm", "lr", "targets", "input_tokens", "cursor", "epoch")

    def trace(path):
        return [[entry[key] for key in keys] for entry in events(path, "step")]

    assert trace(tmp_path / "continuous") == trace(tmp_path / "split")
    for _ in range(5):
        np.testing.assert_array_equal(continuous.sampler.next(), second.sampler.next())
    evaluations = [entry["loss"] for entry in events(tmp_path / "split", "evaluation")]
    assert evaluations == [e["loss"] for e in events(tmp_path / "continuous", "evaluation")]


def test_input_token_limit_and_counters(tmp_path, cache):
    config = make_config(limits={"max_input_tokens": 100, "max_steps": 1000})
    trainer = trainer_for(tmp_path / "r", cache, config)
    assert trainer.fit(resume=False) == "max_input_tokens"
    steps = events(tmp_path / "r", "step")
    assert trainer.counters["input_tokens"] == sum(s["input_tokens"] for s in steps) >= 100
    assert trainer.counters["targets"] == sum(s["targets"] for s in steps)
    assert trainer.counters["microbatches"] == 2 * len(steps)


@pytest.mark.parametrize(
    "changes,field",
    [({"seed": 12}, "training.seed"), ({"microbatch": 2}, "training.microbatch")],
)
def test_incompatible_resume_is_rejected(tmp_path, cache, changes, field):
    trainer_for(tmp_path / "r", cache, make_config(limits={"max_steps": 2})).fit(resume=False)
    with pytest.raises(checkpoint.CheckpointError, match=field):
        trainer_for(tmp_path / "r", cache, make_config(**changes)).fit(resume=True)


def test_resume_rejects_a_different_cache(tmp_path, cache):
    config = make_config(limits={"max_steps": 2})
    trainer_for(tmp_path / "r", cache, config).fit(resume=False)
    other = tmp_path / "other"
    build_fixture(other, seed=6, train=30, validation=8, vocab_size=SMALL.vocab_size, mean=20)
    with pytest.raises(checkpoint.CheckpointError, match="cache.train_ids"):
        trainer_for(tmp_path / "r", other, config).fit(resume=True)


def damage(path):
    data = bytearray((path / "state.pt").read_bytes())
    data[len(data) // 2] ^= 255
    (path / "state.pt").write_bytes(data)


def test_corrupt_and_incomplete_checkpoints(tmp_path, cache):
    config = make_config(intervals={"checkpoint_every": 2}, limits={"max_steps": 6})
    trainer_for(tmp_path / "r", cache, config).fit(resume=False)
    root = tmp_path / "r" / "checkpoints"
    names = [path.name for path in checkpoint.listing(root)]
    assert names == ["step-000000002", "step-000000004", "step-000000006"]
    (root / ".tmp-step-000000099-1").mkdir()
    damage(root / "step-000000006")
    (root / "step-000000004" / "COMPLETE").unlink()
    path, manifest, rejected = checkpoint.latest(root)
    assert manifest["step"] == 2 and len(rejected) == 2
    resumed = trainer_for(tmp_path / "r", cache, config)
    resumed.fit(resume=True)
    assert resumed.counters["step"] == 6
    assert len(events(tmp_path / "r", "checkpoint_rejected")) == 2
    assert len(list(root.glob(".rejected-*"))) == 2  # Moved aside, not deleted.
    for item in checkpoint.listing(root):
        damage(item)
    with pytest.raises(checkpoint.CheckpointError, match="No valid checkpoint"):
        checkpoint.latest(root)


def test_failed_write_keeps_the_previous_checkpoint(tmp_path, cache, monkeypatch):
    trainer = trainer_for(tmp_path / "r", cache, make_config(limits={"max_steps": 2}))
    trainer.fit(resume=False)
    root = tmp_path / "r" / "checkpoints"
    before = [path.name for path in checkpoint.listing(root)]

    def interrupted(_state, path):
        Path(path).write_bytes(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(torch, "save", interrupted)
    second = trainer_for(tmp_path / "r", cache, make_config(limits={"max_steps": 4}))
    with pytest.raises(OSError):
        second.fit(resume=True)
    assert second.run.read_status()["reason"] == "disk_full"
    assert [path.name for path in checkpoint.listing(root)] == before
    assert not list(root.glob(".tmp-*"))
    checkpoint.latest(root)


def test_non_finite_gradients_abort_without_a_step_or_checkpoint(tmp_path, cache, monkeypatch):
    trainer = trainer_for(tmp_path / "r", cache, make_config())
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", lambda *_a, **_k: torch.tensor(float("inf"))
    )
    with pytest.raises(TrainingAbort, match="non_finite_gradient"):
        trainer.fit(resume=False)
    assert trainer.counters["step"] == 0 and not trainer.optimizer.state
    status = trainer.run.read_status()
    assert status["state"] == "aborted" and status["reason"] == "non_finite_gradient"
    assert [p.name for p in checkpoint.listing(trainer.run.checkpoints)] == ["step-000000000"]


def test_low_disk_aborts_before_writing(tmp_path, cache):
    config = make_config(safety={"min_free_disk_gib": 1e9})
    trainer = trainer_for(tmp_path / "r", cache, config)
    with pytest.raises(TrainingAbort, match="disk_space"):
        trainer.fit(resume=False)
    assert not checkpoint.listing(trainer.run.checkpoints)


def sample_line(temperature, age=0.0):
    stamp = datetime.fromtimestamp(time.time() - age, UTC).strftime("%Y-%m-%dT%H:%M:%S.%f0Z")
    return f"{stamp},{temperature},0,0.0,100\n"


def test_thermal_limits_and_stale_telemetry(tmp_path):
    path = tmp_path / "gpu.csv"
    guard = Thermal(path, 80, True, 30)
    assert guard.check() == ("telemetry_unavailable", None)
    path.write_text("utc,temperature_c,fan_rpm,power_percent,memory_mhz\n" + sample_line(55.0))
    assert guard.check() == (None, 55.0)
    path.write_text(sample_line(81.0))
    assert guard.check() == ("thermal_limit", 81.0)
    path.write_text(sample_line(55.0, age=120))
    assert guard.check() == ("telemetry_unavailable", None)
    assert Thermal(path, 80, False, 30).check() == (None, None)


def test_hot_gpu_refuses_to_start(tmp_path, cache):
    path = tmp_path / "gpu.csv"
    path.write_text(sample_line(90.0))
    trainer = trainer_for(tmp_path / "r", cache, make_config(), telemetry=path)
    with pytest.raises(TrainingAbort, match="thermal_limit"):
        trainer.fit(resume=False)
    assert trainer.counters["step"] == 0


def test_heating_during_a_run_stops_with_a_checkpoint(tmp_path, cache, monkeypatch):
    path = tmp_path / "gpu.csv"
    path.write_text(sample_line(50.0))
    trainer = trainer_for(tmp_path / "r", cache, make_config(), telemetry=path)
    original = trainer.step

    def heating():
        metrics = original()
        if metrics["step"] == 3:
            path.write_text(sample_line(85.0))
        return metrics

    monkeypatch.setattr(trainer, "step", heating)
    assert trainer.fit(resume=False) == "thermal_limit"
    assert trainer.run.read_status()["state"] == "stopped"
    assert checkpoint.latest(trainer.run.checkpoints)[1]["step"] == 3


def test_corpus_training_needs_explicit_authorization():
    require_corpus_authorization({"kind": "fixture"}, None)
    for value in (None, "yes", "FASE-05"):
        with pytest.raises(ValueError, match="not authorized"):
            require_corpus_authorization({"kind": "corpus"}, value)


def environment():
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}


def cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "llm_lab.train", *map(str, arguments)],
        cwd=ROOT,
        env=environment(),
        capture_output=True,
        text=True,
        timeout=120,
    )


def wait_for(predicate, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition not reached")


def test_detached_process_pause_stop_signal_and_resume(tmp_path, cache):
    model = tmp_path / "model.json"
    model.write_text(json.dumps({name: getattr(SMALL, name) for name in SMALL.__slots__}))
    config = make_config(
        model_config=str(model),
        limits={"max_steps": 10**7},
        schedule={"total_steps": 10**7},
        intervals={"log_every": 50, "eval_every": 0, "checkpoint_every": 10**6},
    )
    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps(config.to_dict()))
    directory = tmp_path / "run"
    run = RunDirectory(directory)

    def pid():
        return json.loads((directory / "process.json").read_text())["pid"]

    def resume():
        result = cli("resume", "--run-dir", directory, "--detach")
        assert result.returncode == 0, result.stderr + result.stdout

    started = cli(
        "start", "--run-dir", directory, "--config", config_path, "--cache", cache,
        "--device", "cpu", "--detach",
    )  # fmt: skip
    try:
        assert started.returncode == 0, started.stderr + started.stdout
        # The launcher has exited; the trainer leads its own session.
        process = json.loads((directory / "process.json").read_text())
        assert process["session_id"] == process["pid"] != os.getsid(0)
        wait_for(lambda: run.read_status().get("step", 0) > 3)
        again = cli("resume", "--run-dir", directory, "--detach")
        assert again.returncode == 1 and "active process" in again.stderr

        assert cli("pause", "--run-dir", directory).returncode == 0
        wait_for(lambda: run.read_status()["state"] == "paused")
        frozen = run.read_status()["step"]
        time.sleep(0.5)
        assert run.read_status()["step"] == frozen and run.read_status()["alive"]
        assert checkpoint.latest(run.checkpoints)[1]["step"] == frozen
        assert cli("unpause", "--run-dir", directory).returncode == 0
        wait_for(lambda: run.read_status().get("step", 0) > frozen)

        assert cli("stop", "--run-dir", directory).returncode == 0
        wait_for(lambda: not run.active())
        status = run.read_status()
        assert status["state"] == "stopped" and status["reason"] == "stop_request"
        assert checkpoint.latest(run.checkpoints)[1]["step"] == status["step"]

        resume()
        wait_for(lambda: run.read_status().get("step", 0) > status["step"])
        os.kill(pid(), signal.SIGTERM)
        wait_for(lambda: not run.active())
        final = run.read_status()
        assert final["reason"] == "signal_SIGTERM"
        assert checkpoint.latest(run.checkpoints)[1]["step"] == final["step"]

        # A killed process leaves its last complete checkpoint usable.
        resume()
        wait_for(lambda: run.read_status().get("step", 0) > final["step"])
        os.kill(pid(), signal.SIGKILL)
        wait_for(lambda: not run.active())
        assert run.read_status()["state"] == "dead_without_final_status"
        assert checkpoint.latest(run.checkpoints)[1]["step"] == final["step"]
        limit = final["step"] + 2
        completed = cli("resume", "--run-dir", directory, "--max-steps", limit)
        assert completed.returncode == 0, completed.stderr
        assert run.read_status()["step"] == limit
        evaluation = cli("evaluate", "--run-dir", directory, "--max-batches", 2)
        assert evaluation.returncode == 0, evaluation.stderr
        assert json.loads(evaluation.stdout)["targets"] > 0
    finally:
        if run.active():
            os.kill(pid(), signal.SIGKILL)


def test_cli_reports_errors_without_traceback(tmp_path, capsys):
    assert main(["status", "--run-dir", str(tmp_path / "missing")]) == 1
    assert "Not a run directory" in capsys.readouterr().err
