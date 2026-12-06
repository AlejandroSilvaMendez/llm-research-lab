"""CPU fixtures for the external evaluator, the GPU journal, the supervisor and telemetry.

Everything here is synthetic: tiny random models, random token ids, no training, no GPU.
"""

import copy
import hashlib
import json
import random
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evaluate_validation as ev  # noqa: E402
import ledger  # noqa: E402
import p3b  # noqa: E402
from llm_lab.model import Decoder, DecoderConfig  # noqa: E402
from llm_lab.train import checkpoint  # noqa: E402
from llm_lab.train.batching import FragmentSet, evaluation_plan  # noqa: E402
from llm_lab.train.cache import cache_identity, sha256_file, write_cache  # noqa: E402
from llm_lab.train.control import STOP_REQUEST, RunDirectory  # noqa: E402
from llm_lab.train.engine import code_identity, evaluate  # noqa: E402
from llm_lab.train.telemetry import thermal_reason  # noqa: E402

TOKENIZER = "a" * 64


@pytest.fixture
def world(tmp_path):
    torch.manual_seed(1)
    model_dict = json.loads((HERE / "model.json").read_text())
    model_dict.update(vocab_size=64, max_context=16, d_model=16, layers=1, heads=2, d_ff=32,
                      tokenizer_sha256=TOKENIZER)
    config = DecoderConfig(**model_dict)
    model_dict = {name: getattr(config, name) for name in config.__slots__}
    rng = random.Random(7)

    def documents(prefix, count):
        return [(f"{prefix}{n}", [rng.randrange(4, 64) for _ in range(rng.randrange(3, 60))])
                for n in range(count)]

    held = documents("v", 40)
    cache = tmp_path / "evaluation-cache"
    manifest = write_cache(
        cache, {"train": documents("t", 5), "validation": held}, vocab_size=64, kind="corpus",
        provenance={"dataset_id": "DATASET-0002", "logical_sha256": "b" * 64,
                    "tokenizer_sha256": TOKENIZER},
    )
    language = ["en" if n % 3 else "es" for n in range(len(held))]
    labels = tmp_path / "labels.tsv"
    labels.write_text("".join(f"{n}\t{k}\t{language[n]}\n" for n, (k, _) in enumerate(held)))
    by_language = {x: sum(len(ids) + 1 for (_, ids), y in zip(held, language) if y == x)
                   for x in ("en", "es")}
    fragments = FragmentSet(cache, "validation", 16)
    other = {"kind": "corpus", "vocab_size": 64, "train_ids": "c" * 64, "train_offsets": "d" * 64,
             "validation_ids": "e" * 64, "validation_offsets": "f" * 64}
    pins = {
        "model": model_dict,
        "parameters": sum(p.numel() for p in Decoder(config).parameters()),
        "tokenizer_sha256": TOKENIZER,
        "evaluation": {
            "files": {n: sha256_file(cache / n) for n in
                      ("manifest.json", "validation.ids.bin", "validation.offsets.bin")},
            "dataset_id": "DATASET-0002", "logical_sha256": "b" * 64,
            "order_sha256": manifest["splits"]["validation"]["order_sha256"],
            "labels": labels, "labels_sha256": sha256_file(labels),
            "documents": len(held), "targets": fragments.transitions,
            "targets_by_language": by_language, "input_tokens": int(fragments.lengths.sum()),
            "batches": len(evaluation_plan(fragments, 8, 3, None)),
            "microbatch": 8, "seed": 3, "pad_multiple": 8, "precision": "fp32",
        },
    }
    model = Decoder(config)
    counters = {"step": 5, "microbatches": 10, "input_tokens": 100, "targets": 90}

    def make(name, cache_id, *, step=5, **fingerprint):
        record = {"model": model_dict, "cache": cache_id, "training": {"x": 1},
                  "code": code_identity(), **fingerprint}
        state = {"model": model.state_dict(), "counters": {**counters, "step": step},
                 "sampler": {"epoch": 0, "cursor": 10}}
        return checkpoint.save(tmp_path / name, step, state, record, keep_last=2)

    reference = make("ref", cache_identity(manifest))
    control = make("ctl", other)
    pins["reference"] = {
        "step": 5, "state_sha256": checkpoint.verify(reference)["state_sha256"],
        "training_cache": cache_identity(manifest),
        "counters": {"input_tokens": 100, "targets": 90},
        "loss": {"all": 0.0, "en": 0.0, "es": 0.0}, "tolerance": 1e-4,
    }
    pins["control"] = {
        "step": 5, "training_cache": other, "training": {"x": 1},
        "counters": {"microbatches": 10, "input_tokens": 100, "targets": 90},
        "sampler": {"epoch": 0, "cursor": 10},
    }
    truth = evaluate(model, fragments, evaluation_plan(fragments, 8, 3, None),
                     torch.device("cpu"), "fp32", 8)
    return {"pins": pins, "cache": cache, "reference": reference, "control": control,
            "make": make, "truth": truth, "tmp": tmp_path, "labels": labels, "other": other}


def run(world, role="control", path=None, pins=None, **options):
    return ev.evaluate_checkpoint(
        path or world[role], role, world["cache"], pins or world["pins"],
        device_name="cpu", **options)


def changed(world, *keys, value):
    pins = copy.deepcopy(world["pins"])
    target = pins
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    return pins


def test_loss_is_target_weighted_and_split_by_language(world):
    result = run(world)
    metrics = result["metrics"]
    assert metrics["all"]["loss"] == pytest.approx(world["truth"]["loss"], abs=1e-5)
    assert metrics["all"]["targets"] == world["truth"]["targets"]
    assert metrics["en"]["targets"] + metrics["es"]["targets"] == metrics["all"]["targets"]
    weighted = sum(metrics[x]["loss"] * metrics[x]["targets"] for x in ("en", "es"))
    assert weighted / metrics["all"]["targets"] == pytest.approx(metrics["all"]["loss"], abs=1e-9)
    assert result["checkpoint"]["training_cache"] != result["evaluation_cache"]


def test_reference_pass_and_fail_follow_the_tolerance(world):
    first = run(world, "reference")
    assert first["against_reference"]["pass"] is False
    loss = {k: first["metrics"][k]["loss"] + 5e-5 for k in ("all", "en", "es")}
    pins = changed(world, "reference", "loss", value=loss)
    assert run(world, "reference", pins=pins)["against_reference"]["pass"] is True
    loss["es"] += 2e-4
    pins = changed(world, "reference", "loss", value=loss)
    assert run(world, "reference", pins=pins)["against_reference"]["pass"] is False


@pytest.mark.parametrize(("keys", "value", "message"), [
    (("evaluation", "files", "validation.ids.bin"), "0" * 64, "evaluation cache differs"),
    (("evaluation", "logical_sha256"), "0" * 64, "dataset identity"),
    (("evaluation", "order_sha256"), "0" * 64, "row order"),
    (("evaluation", "labels_sha256"), "0" * 64, "label file"),
    (("evaluation", "documents"), 39, "document count"),
    (("evaluation", "targets_by_language"), {"en": 1, "es": 2}, "targets by language"),
    (("evaluation", "targets"), 1, "target count"),
    (("evaluation", "batches"), 1, "batch count"),
    (("evaluation", "input_tokens"), 1, "input tokens"),
    (("tokenizer_sha256",), "9" * 64, "tokenizer differs"),
    (("parameters",), 1, "parameter count"),
])
def test_wrong_pins_are_refused(world, keys, value, message):
    with pytest.raises(ev.Refused, match=message):
        run(world, pins=changed(world, *keys, value=value))


def test_swapped_labels_are_refused_even_with_a_matching_file_hash(world):
    lines = world["labels"].read_text().splitlines()
    a, b = lines[0].split("\t"), lines[1].split("\t")
    a[1], b[1] = b[1], a[1]
    lines[:2] = ["\t".join(a), "\t".join(b)]
    world["labels"].write_text("\n".join(lines) + "\n")
    pins = changed(world, "evaluation", "labels_sha256", value=sha256_file(world["labels"]))
    with pytest.raises(ev.Refused, match="label order"):
        run(world, pins=pins)


def test_tampered_evaluation_bytes_are_refused(world):
    path = world["cache"] / "validation.ids.bin"
    data = bytearray(path.read_bytes())
    data[2] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ev.Refused, match="evaluation cache differs"):
        run(world)


def test_corpus_identities_cannot_be_exchanged(world):
    with pytest.raises(ev.Refused, match="not the reference"):
        run(world, "reference", path=world["control"])
    with pytest.raises(ev.Refused, match="not the control"):
        run(world, "control", path=world["reference"])


@pytest.mark.parametrize(("fingerprint", "message"), [
    ({"training": {"x": 2}}, "trajectory differs"),
    ({"code": {"trajectory_sha256": "0" * 64}}, "different code"),
])
def test_foreign_control_checkpoints_are_refused(world, fingerprint, message):
    path = world["make"]("foreign", world["other"], **fingerprint)
    with pytest.raises(ev.Refused, match=message):
        run(world, path=path)


def test_architecture_mismatch_is_refused(world):
    model = {**world["pins"]["model"], "d_ff": 64}
    with pytest.raises(ev.Refused, match="architecture"):
        run(world, pins=changed(world, "model", value=model))


def test_state_identity_and_integrity(world):
    with pytest.raises(ev.Refused, match="reference state"):
        run(world, "reference", pins=changed(world, "reference", "state_sha256", value="0" * 64))
    state = world["control"] / "state.pt"
    data = bytearray(state.read_bytes())
    data[-10] ^= 1
    state.write_bytes(bytes(data))
    with pytest.raises(checkpoint.CheckpointError):
        run(world)


def test_partial_and_overrun_control_runs(world):
    early = world["make"]("early", world["other"], step=3)
    with pytest.raises(ev.Refused, match="not complete"):
        run(world, path=early)
    assert run(world, path=early, partial=True)["partial"] is True
    late = world["make"]("late", world["other"], step=6)
    with pytest.raises(ev.Refused, match="past the authorized"):
        run(world, path=late, partial=True)
    with pytest.raises(ev.Refused, match="counter differs"):
        run(world, pins=changed(world, "control", "counters",
                                value={"microbatches": 10, "input_tokens": 1, "targets": 90}))
    with pytest.raises(ev.Refused, match="sampler differs"):
        run(world, pins=changed(world, "control", "sampler", value={"epoch": 1, "cursor": 0}))


def test_guard_stops_without_a_result(world):
    with pytest.raises(ev.Refused, match="thermal_limit"):
        run(world, guard=lambda: "thermal_limit")


def new_journal(tmp_path, entries=()):
    path = tmp_path / "gpu-ledger.json"
    path.write_text(json.dumps(list(entries)))
    return path


def test_journal_keeps_interrupted_attempts_and_blocks_retries(tmp_path):
    path = new_journal(tmp_path, [{"stage": "old", "reserved": 900, "used": 100.0}])
    index = ledger.reserve(path, "a", 600)
    ledger.heartbeat(path, index, 45)
    entries = json.loads(path.read_text())
    assert ledger.totals(entries)["issue_s"] == 700 and ledger.totals(entries)["phase_s"] == 600
    with pytest.raises(ledger.BudgetError, match="never closed"):
        ledger.reserve(path, "b", 1)
    for bad in (50, 601):
        with pytest.raises(ledger.BudgetError):
            ledger.reconcile(path, index, bad, "evidence")
    ledger.reconcile(path, index, 90, "owner message")
    assert ledger.totals(json.loads(path.read_text()))["phase_s"] == 90
    with pytest.raises(ledger.BudgetError, match="already closed"):
        ledger.close(path, index, 10)


def test_journal_enforces_both_caps(tmp_path):
    path = new_journal(tmp_path)
    with pytest.raises(ledger.BudgetError, match="exhausted"):
        ledger.reserve(path, "a", ledger.PHASE_CAP_S + 1)
    path = new_journal(tmp_path, [{"stage": "old", "reserved": 1, "used": ledger.ISSUE_CAP_S - 10}])
    with pytest.raises(ledger.BudgetError, match="exhausted"):
        ledger.reserve(path, "a", 11)
    with pytest.raises(FileNotFoundError):
        ledger.reserve(tmp_path / "missing.json", "a", 1)


def csv(path, samples):
    now = datetime.now(UTC)
    lines = ["utc,temperature_c,fan_rpm,power_percent,memory_mhz"]
    lines += [f"{(now - timedelta(seconds=age)).strftime('%Y-%m-%dT%H:%M:%S.%f')}0Z,{t},0,0.0,0"
              for age, t in samples]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="ascii")
    return path


@pytest.mark.parametrize(("samples", "reason"), [
    ([(1, 55.0), (0, 56.0)], None),
    ([(60, 55.0)], "telemetry_unavailable"),
    ([(0, 80.0)], "thermal_limit"),
    ([(0, 0.0)], "telemetry_unavailable"),
    ([(age, 76.0) for age in range(31, -1, -1)], "sustained_heat"),
])
def test_telemetry_rules(tmp_path, samples, reason):
    assert thermal_reason(csv(tmp_path / "gpu.csv", samples)) == reason


def test_missing_telemetry(tmp_path):
    assert thermal_reason(tmp_path / "none.csv") == "telemetry_unavailable"


def python(code):
    return [sys.executable, "-B", "-c", code]


def test_supervisor_requests_the_engine_stop_on_heat(tmp_path):
    run_dir = RunDirectory(tmp_path / "run")
    run_dir.path.mkdir()
    journal = new_journal(tmp_path)
    child = ("import time,pathlib,sys\n"
             f"p=pathlib.Path({str(run_dir.path / STOP_REQUEST)!r})\n"
             "for _ in range(200):\n"
             "    if p.exists(): sys.exit(0)\n"
             "    time.sleep(0.05)\n"
             "sys.exit(3)\n")
    hot = csv(tmp_path / "gpu.csv", [(0, 81.0)])
    outcome = p3b.supervise(python(child), None, "t", 600, hot, run=run_dir, journal=journal,
                            poll=0.1)
    assert outcome == {"returncode": 0, "supervisor_reason": "thermal_limit"}
    entry = json.loads(journal.read_text())[0]
    assert 0 < entry["used"] < 30


def test_supervisor_ends_a_process_at_the_reservation(tmp_path):
    journal = new_journal(tmp_path)
    started = time.monotonic()
    outcome = p3b.supervise(python("import time; time.sleep(60)"), None, "t", 121,
                            tmp_path / "none.csv", journal=journal, poll=0.1)
    assert outcome["supervisor_reason"] == "reservation_end" and outcome["returncode"] != 0
    assert time.monotonic() - started < 30
    assert "used" in json.loads(journal.read_text())[0]


def started(**changes):
    return {"stage": "P3b start", "phase": "P3b", "reserved": 14400, "used": 100.0, **changes}


def authorized_run(tmp_path, monkeypatch, entries=None):
    """run.json as the engine writes it for the command the launcher issues."""
    command = p3b.trainer("start", tmp_path / "gpu.csv", 14400)
    seconds = float(command[command.index("--max-seconds") + 1])
    config = p3b.pinned_config().with_limits(max_steps=None, max_seconds=seconds).to_dict()
    journal = tmp_path / "ledger.json"
    journal.write_text(json.dumps([started()] if entries is None else entries))
    monkeypatch.setattr(p3b, "RUN", tmp_path)
    monkeypatch.setattr(p3b, "LEDGER", journal)
    return {"config": config, "cache": str(p3b.CACHE.resolve()), "device": "gpu",
            "corpus_authorization": p3b.RECEIPT}


def check(tmp_path, settings):
    (tmp_path / "run.json").write_text(json.dumps(settings))
    p3b.check_run_settings()


def leaves(node, prefix=()):
    for key, value in node.items():
        if isinstance(value, dict):
            yield from leaves(value, (*prefix, key))
        else:
            yield (*prefix, key), value


def other(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return value + 1
    if isinstance(value, str):
        return value + "x"
    if isinstance(value, list):
        return [*value, 1]
    return 1


def at(config, path):
    for key in path[:-1]:
        config = config[key]
    return config


def test_engine_written_run_is_accepted_without_touching_it(tmp_path, monkeypatch):
    good = authorized_run(tmp_path, monkeypatch)
    assert good["config"]["limits"]["max_seconds"] == 13980
    check(tmp_path, good)
    before = (tmp_path / "run.json").read_bytes()
    p3b.check_run_settings()
    assert (tmp_path / "run.json").read_bytes() == before


@pytest.mark.parametrize("limit", [15000, 13979, 13981, 14400, 600, 0, -1, None, 10**9])
def test_wrong_time_limits_are_refused(tmp_path, monkeypatch, limit):
    settings = authorized_run(tmp_path, monkeypatch)
    settings["config"]["limits"]["max_seconds"] = limit
    with pytest.raises(p3b.Refused, match="configuration"):
        check(tmp_path, settings)


@pytest.mark.parametrize("entries", [
    [], [started(), started()], [started(reserved=14000)], [started(reserved=16200)],
    [started(phase="other")], [started(stage="P3b historical reproduction")],
    [{k: v for k, v in started().items() if k != "used"}],
])
def test_time_limit_needs_the_recorded_reservation(tmp_path, monkeypatch, entries):
    settings = authorized_run(tmp_path, monkeypatch, entries)
    with pytest.raises(p3b.Refused, match="reservation"):
        check(tmp_path, settings)


def test_a_new_seed_is_refused(tmp_path, monkeypatch):
    settings = authorized_run(tmp_path, monkeypatch)
    settings["config"]["seed"] = 20261205
    with pytest.raises(p3b.Refused, match="configuration"):
        check(tmp_path, settings)


def test_any_other_configuration_change_is_refused(tmp_path, monkeypatch):
    good = authorized_run(tmp_path, monkeypatch)
    fields = list(leaves(good["config"]))
    assert len(fields) > 20
    for path, value in fields:
        changed, removed, added = (copy.deepcopy(good) for _ in range(3))
        at(changed["config"], path)[path[-1]] = other(value)
        del at(removed["config"], path)[path[-1]]
        at(added["config"], path)["unexpected"] = 1
        for settings in (changed, removed, added):
            with pytest.raises(p3b.Refused, match="configuration"):
                check(tmp_path, settings)
    print(f"{len(fields)} fields")


def test_resume_only_accepts_the_authorized_run(tmp_path, monkeypatch):
    good = authorized_run(tmp_path, monkeypatch)
    check(tmp_path, good)
    for key, value in (("device", "cpu"), ("corpus_authorization", "x"), ("cache", "/x")):
        with pytest.raises(p3b.Refused):
            check(tmp_path, {**good, key: value})
    extended = copy.deepcopy(good)
    extended["config"]["limits"]["max_steps"] = 63081
    with pytest.raises(p3b.Refused, match="configuration"):
        check(tmp_path, extended)


def test_commands_never_extend_or_relax_the_run(tmp_path):
    for action in ("start", "resume"):
        command = p3b.trainer(action, tmp_path / "gpu.csv", 12000)
        assert "--max-steps" not in command and "--allow-code-change" not in command
        assert "--detach" not in command and "--telemetry" in command


def test_training_needs_a_passed_reproduction(tmp_path, monkeypatch):
    monkeypatch.setattr(p3b, "RESULTS", tmp_path)
    with pytest.raises(p3b.Refused, match="not been run"):
        p3b.reference_passed()
    result = {"role": "reference", "against_reference": {"pass": False},
              "evaluator_sha256": p3b.sha(HERE / "evaluate_validation.py"),
              "checkpoint": {"step": 69097}}
    (tmp_path / "reference.json").write_text(json.dumps(result))
    with pytest.raises(p3b.Refused, match="failed"):
        p3b.reference_passed()
    result["against_reference"]["pass"] = True
    (tmp_path / "reference.json").write_text(json.dumps(result))
    p3b.reference_passed()
    result["evaluator_sha256"] = hashlib.sha256(b"other").hexdigest()
    (tmp_path / "reference.json").write_text(json.dumps(result))
    with pytest.raises(p3b.Refused, match="changed"):
        p3b.reference_passed()


@pytest.mark.parametrize("action", ["reproduce", "train", "resume", "evaluate-final"])
def test_gpu_actions_need_authorization(action, monkeypatch):
    monkeypatch.setenv("P3B_CHILD", "1")
    monkeypatch.setenv("PYTHONPATH", str(p3b.CHECKOUT / "src"))
    with pytest.raises(p3b.Refused, match="authorization"):
        p3b.main([action, "--telemetry", "x"])
