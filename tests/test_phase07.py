"""Inference and evaluation of FASE 07, on authored text and tiny random models."""

import http.client
import json
import threading

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("tokenizers")
torch = pytest.importorskip("torch")

from llm_lab.evaluation import battery, overlap, reserved, scoring  # noqa: E402
from llm_lab.inference import loader, utf8, web  # noqa: E402
from llm_lab.inference.generate import BANNED, Generator, Sampling, choose  # noqa: E402
from llm_lab.model import Decoder, DecoderConfig  # noqa: E402
from llm_lab.tokenizer.core import ByteLevelBPE  # noqa: E402
from llm_lab.train import checkpoint  # noqa: E402
from llm_lab.train.batching import FragmentSet  # noqa: E402
from llm_lab.train.cache import build_fixture  # noqa: E402

TEXTS = [
    "El niño añadió azúcar al café mientras la ñandú corría. 😀",
    "The quick brown fox jumps over the lazy dog. Café naïve façade.",
    "La canción del año sonó en la estación; ¡qué emoción! 🎵",
] * 20
CONTEXT = 32


@pytest.fixture(scope="module")
def tokenizer():
    return ByteLevelBPE.fit(TEXTS, 320, min_frequency=1)


def tiny_config(tokenizer, context=CONTEXT):
    return DecoderConfig(
        vocab_size=tokenizer.vocab_size, pad_id=0, bos_id=1, eos_id=2, reserved_id=3,
        d_model=32, layers=2, heads=4, d_ff=48, max_context=context, dropout=0.0,
        rope_theta=10000.0, rms_epsilon=1e-6, init_std=0.02, seed=7, tokenizer_sha256="a" * 64,
    )  # fmt: skip


@pytest.fixture(scope="module")
def generator(tokenizer):
    torch.manual_seed(0)
    model = Decoder(tiny_config(tokenizer)).eval().requires_grad_(False)
    return Generator(loader.LoadedModel(model, tokenizer, model.config, {}))


def test_token_bytes_rebuild_every_text(tokenizer):
    table = utf8.token_bytes(tokenizer)
    for text in set(TEXTS) | {"áéíóú ñÑ ¿? — € 𝄞 👩‍👩‍👧"}:
        ids = tokenizer.encode(text)
        assert b"".join(table[i] for i in ids).decode("utf-8") == text
        stream = utf8.Utf8Stream()
        pieces = [stream.push(table[i]) for i in ids]
        assert "".join(pieces) + stream.finish() == text


def test_stream_holds_partial_characters_and_replaces_invalid_ones():
    stream = utf8.Utf8Stream()
    emoji = "😀".encode()
    assert [stream.push(bytes([b])) for b in emoji] == ["", "", "", "😀"]
    assert stream.push("ñ".encode()[:1]) == ""
    assert stream.pending == 1
    assert stream.finish() == "�"
    broken = utf8.Utf8Stream()
    assert broken.push(b"\xff" + b"a") == "�a"
    assert broken.push(b"\xc3" + b"(") == "�("


def test_every_token_sequence_decodes_like_the_tokenizer(tokenizer):
    table = utf8.token_bytes(tokenizer)
    generator = np.random.default_rng(3)
    for _ in range(200):
        ids = [int(i) for i in generator.integers(4, tokenizer.vocab_size, 12)]
        stream = utf8.Utf8Stream()
        text = "".join(stream.push(table[i]) for i in ids) + stream.finish()
        assert text == tokenizer.decode(ids)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_new_tokens": 0}, {"max_new_tokens": 2000}, {"max_new_tokens": 1.5},
        {"temperature": 0}, {"temperature": float("nan")}, {"temperature": 6},
        {"top_p": 0}, {"top_p": 1.1}, {"top_k": -1}, {"seed": -1}, {"greedy": 1},
    ],
)  # fmt: skip
def test_sampling_ranges_are_validated(changes):
    with pytest.raises(ValueError):
        Sampling(**changes)


def test_choose_never_picks_pad_bos_or_reserved():
    logits = torch.zeros(10)
    logits[list(BANNED)] = 100.0
    generator = torch.Generator().manual_seed(0)
    for sampling in (Sampling(greedy=True), Sampling(top_k=0, top_p=1.0, temperature=5.0)):
        for _ in range(200):
            assert choose(logits, sampling, generator) not in BANNED


def test_top_k_and_top_p_restrict_the_choices():
    logits = torch.tensor([0.0, 0.0, 1.0, 0.0, 9.0, 8.0, 7.0, 0.0])
    generator = torch.Generator().manual_seed(1)
    picks = {choose(logits, Sampling(top_k=2, top_p=1.0), generator) for _ in range(300)}
    assert picks == {4, 5}
    picks = {choose(logits, Sampling(top_k=0, top_p=0.5, temperature=1.0), generator)
             for _ in range(100)}  # fmt: skip
    assert picks == {4}
    assert choose(logits, Sampling(greedy=True), generator) == 4
    with pytest.raises(ValueError):
        choose(torch.tensor([0.0, float("nan"), 0, 0, 0]), Sampling(), generator)


def test_generation_is_reproducible_and_leaves_weights_alone(generator):
    before = loader.weights_digest(generator.model)
    sampling = Sampling(max_new_tokens=20, seed=5, temperature=2.0, top_k=0, top_p=1.0)
    first = generator.complete("El niño", sampling)
    assert generator.complete("El niño", sampling)["ids"] == first["ids"]
    other = generator.complete("El niño", Sampling(max_new_tokens=20, seed=6, temperature=2.0))
    assert other["ids"] != first["ids"]
    assert loader.weights_digest(generator.model) == before
    assert not any(p.requires_grad for p in generator.model.parameters())


def test_eos_stops_and_is_not_shown(generator, monkeypatch):
    def always_eos(_window):
        logits = torch.zeros(generator.config.vocab_size)
        logits[2] = 50.0
        return logits

    monkeypatch.setattr(generator, "logits", always_eos)
    result = generator.complete("hola", Sampling(max_new_tokens=8, greedy=True))
    assert (result["stop_reason"], result["ids"], result["completion"]) == ("eos", [2], "")


def test_context_slides_without_exceeding_positions_or_adding_controls(generator, monkeypatch):
    windows = []
    original = generator.logits

    def record(window):
        windows.append(list(window))
        logits = original(window).clone()
        logits[2] = -100.0
        return logits

    monkeypatch.setattr(generator, "logits", record)
    prompt = "La canción del año. " * 12
    result = generator.complete(prompt, Sampling(max_new_tokens=6, greedy=True))
    assert result["prompt_tokens"] > CONTEXT
    assert result["window_slid"] and result["prompt_tokens_outside_first_window"] > 0
    assert all(len(w) == CONTEXT and not {0, 1, 2, 3} & set(w) for w in windows)
    short = generator.encode_prompt("a")
    assert short[0] == 1 and 1 not in short[1:]
    literal = generator.encode_prompt("<|eos|>")
    assert 2 not in literal


def test_guard_stops_generation(generator):
    generator.guard = lambda: "thermal_limit"
    try:
        result = generator.complete("a", Sampling(max_new_tokens=4))
    finally:
        generator.guard = None
    assert (result["stop_reason"], result["new_tokens"]) == ("thermal_limit", 0)


def saved_checkpoint(tmp_path, tokenizer, mutate=None):
    config = tiny_config(tokenizer)
    directory = tmp_path / "tok"
    directory.mkdir()
    tokenizer.save(directory / "tokenizer.json")
    from llm_lab.data.acquisition import sha256, write_json

    digest = sha256(directory / "tokenizer.json")
    write_json(
        directory / "metadata.json",
        {"schema_version": 1, "tokenizer_sha256": digest, "signature": tokenizer.signatures,
         "vocab_size": tokenizer.vocab_size},
    )  # fmt: skip
    values = {name: getattr(config, name) for name in config.__slots__}
    values["tokenizer_sha256"] = digest
    config = DecoderConfig(**values)
    (tmp_path / "model.json").write_text(json.dumps(values))
    state = Decoder(config).state_dict()
    if mutate:
        mutate(state)
    path = checkpoint.save(
        tmp_path / "checkpoints", 3, {"model": state, "counters": {"step": 3}},
        {"model": values}, keep_last=2,
    )  # fmt: skip
    return {
        "checkpoint": str(path.relative_to(tmp_path)), "step": 3,
        "state_sha256": checkpoint.verify(path)["state_sha256"],
        "parameters": config.parameter_count, "model_config": "model.json",
        "tokenizer": "tok", "tokenizer_sha256": digest,
    }  # fmt: skip


def test_loader_verifies_pin_and_weights(tmp_path, tokenizer):
    pin = saved_checkpoint(tmp_path, tokenizer)
    loaded = loader.load_model(pin, root=tmp_path)
    assert not loaded.model.training and loaded.info["parameters"] == pin["parameters"]
    for key, value in (("state_sha256", "0" * 64), ("parameters", 1), ("step", 4),
                       ("tokenizer_sha256", "b" * 64)):  # fmt: skip
        with pytest.raises(ValueError):
            loader.load_model({**pin, key: value}, root=tmp_path)
    with (tmp_path / pin["checkpoint"] / "state.pt").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(checkpoint.CheckpointError):
        loader.load_model(pin, root=tmp_path)


def test_loader_rejects_non_finite_weights(tmp_path, tokenizer):
    def poison(state):
        state["final_norm.weight"][0] = float("nan")

    pin = saved_checkpoint(tmp_path, tokenizer, poison)
    with pytest.raises(ValueError, match="non-finite"):
        loader.load_model(pin, root=tmp_path)


def documents_from(cache, split):
    ids, offsets = reserved.cached_split(cache, split)
    count = len(offsets) - 1
    languages = (np.arange(count) % 2).astype(np.uint8)
    return reserved.Documents(ids, offsets, languages, np.full(count, 100))


def test_evaluation_fragments_match_the_training_fragmentation(tmp_path):
    cache = tmp_path / "cache"
    build_fixture(cache, train=30, validation=12, mean=40)
    trained = FragmentSet(cache, "validation", 16)
    mine = reserved.DocumentFragments(documents_from(cache, "validation"), 16)
    assert np.array_equal(trained.starts, mine.starts)
    assert np.array_equal(trained.lengths, mine.lengths)
    assert trained.transitions == mine.transitions
    with pytest.raises(ValueError):
        FragmentSet(cache, "test", 16)


def test_test_documents_need_the_phase_authorization(tmp_path):
    for value in (None, "FASE-06", "yes"):
        with pytest.raises(PermissionError):
            reserved.build_test_cache(tmp_path / "x", {}, authorization=value)


def test_scores_match_the_model_loss_and_split_by_language(tmp_path, tokenizer, generator):
    cache = tmp_path / "cache"
    build_fixture(cache, train=30, validation=12, mean=40, vocab_size=tokenizer.vocab_size)
    docs = documents_from(cache, "validation")
    fragments = reserved.DocumentFragments(docs, CONTEXT)
    nll, targets = scoring.model_scores(generator, fragments, batch_size=4, pad_multiple=8)
    everything = torch.from_numpy(fragments.collate(np.arange(len(fragments)), 8))
    reference = generator.model(everything, compute_loss=True)
    assert targets.sum() == reference.target_count.item() == fragments.transitions
    assert nll.sum() / targets.sum() == pytest.approx(reference.loss.item(), rel=1e-5)
    summary = scoring.summarize(docs, fragments, nll, targets, resamples=50, seed=1)
    assert summary["en"]["targets"] + summary["es"]["targets"] == summary["global"]["targets"]
    low, high = summary["global"]["loss_95ci"]
    assert low <= summary["global"]["loss"] <= high
    assert summary["global"]["bits_per_byte"] == pytest.approx(
        nll.sum() / np.log(2) / docs.sizes.sum()
    )


def test_count_baselines_match_a_hand_computation():
    docs = reserved.Documents(
        np.array([1, 5, 2, 1, 5, 2], np.uint16), np.array([0, 3, 6], np.uint64),
        np.zeros(2, np.uint8), np.array([1, 1]),
    )  # fmt: skip
    fragments = reserved.DocumentFragments(docs, 8)
    scores = scoring.CountBaselines(fragments, 8).scores(fragments)
    # Targets 5 and 2 appear twice each among four train targets.
    assert scores["unigram_add_one"][0] == pytest.approx(-2 * np.log(3 / 12))
    assert scores["bigram_add_one"][0] == pytest.approx(-2 * np.log(3 / 10))
    assert scores["uniform"][0] == pytest.approx(2 * np.log(8))


def test_overlap_and_generation_matches():
    train = np.array([1, 10, 11, 12, 13, 14, 2, 1, 20, 21, 22, 2], np.uint16)
    offsets = np.array([0, 7, 12], np.uint64)
    held = reserved.Documents(
        np.array([1, 11, 12, 13, 99, 2, 1, 20, 21, 22, 2], np.uint16),
        np.array([0, 6, 11], np.uint64), np.array([0, 1], np.uint8), np.array([1, 1]),
    )  # fmt: skip
    result = overlap.split_overlap(train, offsets, held, 3)
    assert result["global"]["documents_identical_to_train"] == 1
    assert result["en"]["windows"] == 2 and result["en"]["windows_seen_in_train"] == 1
    assert result["es"]["share_seen"] == 1.0
    matches = overlap.generation_matches(
        train, offsets, [[7, 11, 12, 13, 14, 7], [14, 20], [], [88]], report_width=3
    )
    assert [m["longest_match"] for m in matches] == [4, 1, 0, 0]  # Never across documents.
    assert matches[0]["matched_windows"] == 2 and matches[0]["train_documents"] == 1


def test_fact_criteria_and_descriptions():
    correct = battery.fact_correct
    assert correct(" Paris, and", " Paris", [" London"])
    assert correct(" the city of Paris.", " Paris", [" London"])
    assert not correct(" London, near Paris", " Paris", [" London"])
    assert not correct(" Parisian", " Paris", [])
    assert not correct(" " + "x " * 30 + "Paris", " Paris", [])
    assert battery.repeated_share([1, 2, 3, 4, 1, 2, 3, 4]) == pytest.approx(0.2)
    assert battery.guess_language("el gato de la casa y el perro") == "es"
    assert battery.guess_language("zzz") == "unclear"
    low, high = battery.wilson(0, 20)
    assert low == 0 and 0.1 < high < 0.2


def test_battery_keeps_every_output(generator):
    prompts = [{"id": "a", "language": "es", "category": "x", "prompt": "El niño"}]
    decodings = {"greedy": {"greedy": True, "max_new_tokens": 4},
                 "sample": {"seed": 3, "max_new_tokens": 4}}  # fmt: skip
    records = battery.run_battery(generator, prompts, decodings)
    assert [r["decoding"] for r in records] == ["greedy", "sample"]
    facts = battery.run_facts(
        generator, [{"id": "f", "language": "en", "prompt": "The", "answer": " fox",
                     "distractors": [" dog", " the", " lazy"]}],
    )  # fmt: skip
    assert facts["summary"]["global"]["probes"] == 1


@pytest.fixture
def server(generator):
    instance = web.create_server(generator, 0)
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance.server_address[1]
    instance.shutdown()
    instance.server_close()


def request(port, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


def test_web_page_streams_and_rejects_foreign_requests(server):
    status, page = request(server, "GET", "/")
    assert status == 200 and b"GEN-00" in page
    assert request(server, "GET", "/", headers={"Host": "evil.example"})[0] == 403
    body = json.dumps({"prompt": "El", "max_new_tokens": 3, "seed": 1})
    assert request(server, "POST", "/generate", body)[0] == 403
    allowed = {"X-GEN00": "1", "Content-Type": "application/json"}
    assert request(server, "POST", "/generate", body, {**allowed, "Host": "evil.example"})[0] == 403
    status, data = request(server, "POST", "/generate", body, allowed)
    events = [json.loads(line) for line in data.splitlines()]
    assert status == 200 and events[-1]["type"] == "end"
    for bad in ({"prompt": "x", "temperature": -1}, {"prompt": 3}, {"prompt": "x", "path": 1}):
        assert request(server, "POST", "/generate", json.dumps(bad), allowed)[0] == 400
    assert request(server, "GET", "/../secret")[0] == 404
