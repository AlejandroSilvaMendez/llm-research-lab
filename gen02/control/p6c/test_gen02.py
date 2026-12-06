"""P6.3 operational tests: admission, reader, cache gate, WSD resume and launcher. CPU, synthetic."""
import copy
import gzip
import json
import os
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch

import gen02_data as g
import launcher as L
from llm_lab.model import DecoderConfig
from llm_lab.train import checkpoint
from llm_lab.train.batching import FragmentSet
from llm_lab.train.cache import build_fixture, write_cache
from llm_lab.train.config import ROOT as CODE, TrainConfig
from llm_lab.train.control import RunDirectory
from llm_lab.train.engine import Trainer

HERE = Path(__file__).resolve().parent
SMALL = replace(DecoderConfig.from_json(CODE / "configs/model/gen00.json"), vocab_size=97, d_model=32,
                layers=2, heads=4, d_ff=48, max_context=16, dropout=0.1)


def synthetic(tmp_path, count=60):
    roots = {"base": tmp_path / "base", "adiciones_r2": tmp_path / "r2"}
    for path in roots.values():
        path.mkdir()
    documents, selection = {}, {}
    for n in range(count):
        data = " ".join(str(4 + (n * 7 + k) % 90) for k in range(3 + n * 5 % 47)).encode()
        identity = sha256(data + str(n).encode()).hexdigest()
        origin = "adiciones_r2" if n % 5 == 0 else "base"
        (roots[origin] / identity).write_bytes(data)
        language = "es" if n % 2 else "en"
        documents[identity] = {"language": language, "origin": origin, "content_hash": sha256(data).hexdigest(),
                               "license": "fixture", "content": len(data.split()), "bytes": len(data)}
        selection[identity] = language, 1 + n % 4
    return roots, documents, selection


def encode(texts):
    return [[int(w) for w in text.split()] for text in texts]


# ---------------------------------------------------------------- admission and reader

@pytest.mark.parametrize("defect,message", [
    ("outside", "outside"), ("protected", "protected"), ("excluded", "excluded"),
    ("license", "licence"), ("language", "language"), ("exposures", "exposures")])
def test_admission_refuses_before_any_byte_is_read(tmp_path, defect, message):
    _, documents, selection = synthetic(tmp_path)
    first = next(iter(selection))
    excluded, matches = {"list": set()}, {}
    assert g.admit(selection, documents, excluded, matches) == len(selection)
    if defect == "outside":
        del documents[first]
    elif defect == "protected":
        matches[first] = ["fingerprint"]
    elif defect == "excluded":
        excluded["list"] = {first}
    elif defect == "license":
        documents[first]["license"] = ""
    elif defect == "language":
        selection[first] = "es" if selection[first][0] == "en" else "en", 1
    else:
        selection[first] = selection[first][0], 5
    with pytest.raises(g.Refused, match=message):
        g.admit(selection, documents, excluded, matches)


def test_reader_serves_only_admitted_intact_documents(tmp_path):
    roots, documents, selection = synthetic(tmp_path)
    read = g.real_reader(documents, roots)
    identity = next(iter(documents))
    original = read(identity)
    with pytest.raises(g.Refused, match="outside"):
        read("0" * 64)
    path = roots[documents[identity]["origin"]] / identity
    path.write_bytes(original[::-1])
    with pytest.raises(g.Refused, match="digest"):
        read(identity)
    path.unlink()
    (tmp_path / "elsewhere").write_bytes(original)
    path.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(g.Refused):
        read(identity)


def test_reading_order_is_deterministic_and_counts_exposures(tmp_path):
    _, _, selection = synthetic(tmp_path)
    rows = g.plan_rows(selection)
    assert rows == g.plan_rows(dict(reversed(list(selection.items()))))
    assert len(rows) == sum(n for _, n in selection.values())
    assert rows != g.plan_rows(selection, seed="other")
    first = g.write_plan(tmp_path / "a.gz", rows)
    assert first == g.write_plan(tmp_path / "b.gz", rows)
    assert (tmp_path / "a.gz").read_bytes() == (tmp_path / "b.gz").read_bytes()


# ---------------------------------------------------------------- cache

def built(tmp_path, approval=True, **override):
    roots, documents, selection = synthetic(tmp_path)
    rows = g.plan_rows(selection)
    record = tmp_path / "approval.json"
    values = {"decision": g.DECISIONS[0], "owner_statement": "fixture", "plan_rows_sha256": "p",
              "selection_sha256": "s", **override}
    if approval:
        record.write_text(json.dumps(values))
    validation = [(f"v:{n}", [5, 6, 7]) for n in range(8)]
    g.build_cache(tmp_path / "cache", rows, documents, g.real_reader(documents, roots), encode, validation,
                  approval=record, plan_sha256="p", selection_sha256="s", vocab_size=97,
                  provenance={"dataset_id": "FIXTURE-GEN02"})
    return tmp_path / "cache", rows, documents


@pytest.mark.parametrize("change", [None, {"decision": "otra"}, {"owner_statement": ""},
                                    {"plan_rows_sha256": "x"}, {"selection_sha256": "x"}])
def test_corpus_cache_needs_an_approval_that_names_this_plan(tmp_path, change):
    with pytest.raises(g.Refused):
        built(tmp_path, approval=change is not None, **(change or {}))
    assert not (tmp_path / "cache").exists()
    assert not list(tmp_path.glob(".token-cache-*"))


def test_real_approval_and_cache_match_the_admission_and_authorize_no_training():
    admission = json.loads((L.ROOT / "admission.json").read_text())
    record = g.require_approval(g.APPROVAL, admission["plan"]["plan_rows_sha256"], admission["selection"]["sha256"])
    assert record["decision"] == "pasada-mecanica-ds1-completada"
    manifest = json.loads((L.CACHE / "manifest.json").read_text())
    for key in ("ids_sha256", "offsets_sha256", "order_sha256"):
        assert manifest["splits"]["train"][key] == admission["expected_train_cache"][key]
    assert manifest["provenance"]["approval_sha256"] == g.digest_file(g.APPROVAL)
    assert not L.AUTHORIZATION.exists()


def test_built_cache_matches_plan_windows_targets_and_balance(tmp_path):
    cache, rows, documents = built(tmp_path)
    report = g.verify_built(cache, rows, documents, context=16)
    assert report["rows"] == len(rows)
    assert report["targets"] == sum(documents[i]["content"] + 1 for i, _ in rows)
    with pytest.raises(g.Refused, match="order|row lengths"):
        g.verify_built(cache, rows[::-1], documents, context=16)
    path = cache / "train.ids.bin"
    data = bytearray(path.read_bytes())
    data[2] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="integrity"):
        g.verify_built(cache, rows, documents, context=16)


def test_wrong_token_count_publishes_nothing(tmp_path):
    roots, documents, selection = synthetic(tmp_path)
    next(iter(documents.values()))["content"] += 1
    with pytest.raises(g.Refused, match="token count"):
        write_cache(tmp_path / "cache", {"train": g.encoded_rows(g.plan_rows(selection), documents,
                    g.real_reader(documents, roots), encode), "validation": [("v", [5])]},
                    vocab_size=97, kind="fixture", provenance={})
    assert not (tmp_path / "cache").exists()


# ---------------------------------------------------------------- WSD, resume and continuation

def config(**changes):
    data = {"schema_version": 1, "name": "fixture", "model_config": "unused", "seed": 11, "precision": "fp32",
            "microbatch": 3, "accumulation": 2, "grad_clip": 1.0,
            "optimizer": {"lr": 3e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1},
            "schedule": {"kind": "wsd", "warmup_steps": 3, "total_steps": 20, "decay_steps": 6, "min_lr": 3e-4},
            "batching": {"pool_batches": 4, "pad_multiple": 4},
            "limits": {"max_steps": 20, "max_input_tokens": None, "max_seconds": None},
            "intervals": {"log_every": 50, "eval_every": 0, "eval_batches": 2, "checkpoint_every": 7, "keep_last": 2},
            "safety": {"vram_limit_gib": 8, "min_free_disk_gib": 0, "max_gpu_c": 80, "require_telemetry": False,
                       "telemetry_stale_s": 5}}
    for key, value in changes.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) else value
    return TrainConfig.from_dict(data)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "cache"
    build_fixture(path, train=120, validation=12, vocab_size=97, mean=40)
    return path


def train(run, settings, data, resume=False):
    trainer = Trainer(RunDirectory(run), settings, data, "cpu", model_config=SMALL)
    trainer.run.path.mkdir(parents=True, exist_ok=True)
    with trainer.run.lock():
        trainer.fit(resume=resume)
    return trainer


def final_state(run):
    path, manifest, _ = checkpoint.latest(Path(run) / "checkpoints")
    return checkpoint.load(path, manifest["fingerprint"]), manifest


def same(a, b, name="state"):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), name
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), name
        for key in a:
            if key not in ("train_seconds", "config"):
                same(a[key], b[key], f"{name}.{key}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), name
        for n, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{name}.{n}")
    else:
        assert a == b, name


def test_plateau_stop_resume_and_terminal_branch_are_bit_exact(tmp_path, cache):
    straight = train(tmp_path / "a", config(), cache)
    reference, _ = final_state(tmp_path / "a")
    train(tmp_path / "b", config(limits={"max_steps": 14}), cache)
    plateau, _ = final_state(tmp_path / "b")
    assert plateau["schedule"] == {"completed_steps": 14, "next_lr": 3e-3}
    kept = L.preserve_plateau(tmp_path / "b", tmp_path / "meseta", 14)
    copied = checkpoint.verify(kept["preserved"])
    train(tmp_path / "b", config(), cache, resume=True)
    resumed, _ = final_state(tmp_path / "b")
    same(reference, resumed)
    assert reference["schedule"]["next_lr"] == pytest.approx(3e-4)
    assert resumed["counters"]["step"] == 20 and resumed["sampler"] == reference["sampler"]
    # In the real run retention drops the plateau checkpoint, so the preserved copy must rebuild the branch.
    branch = tmp_path / "c/checkpoints"
    branch.mkdir(parents=True)
    import shutil
    shutil.copytree(kept["preserved"], branch / checkpoint.name_for(14))
    assert checkpoint.verify(branch / checkpoint.name_for(14))["state_sha256"] == copied["state_sha256"]
    train(tmp_path / "c", config(), cache, resume=True)
    same(reference, final_state(tmp_path / "c")[0])
    assert straight.counters["step"] == 20


@pytest.mark.parametrize("changes,field", [
    ({"schedule": {"total_steps": 40}}, "total_steps"), ({"schedule": {"decay_steps": 4}}, "decay_steps"),
    ({"schedule": {"warmup_steps": 2}}, "warmup_steps"), ({"optimizer": {"lr": 2e-3}}, "lr"),
    ({"optimizer": {"weight_decay": 0.0}}, "weight_decay"), ({"seed": 12}, "seed"),
    ({"microbatch": 4}, "microbatch"), ({"accumulation": 1}, "accumulation"),
    ({"batching": {"pool_batches": 2}}, "pool_batches"), ({"grad_clip": 0.5}, "grad_clip")])
def test_incompatible_continuation_is_rejected(tmp_path, cache, changes, field):
    train(tmp_path / "run", config(limits={"max_steps": 7}), cache)
    with pytest.raises(checkpoint.CheckpointError, match=field):
        train(tmp_path / "run", config(**changes), cache, resume=True)


def test_new_selection_is_not_a_resume_and_limits_are_free(tmp_path, cache):
    train(tmp_path / "run", config(limits={"max_steps": 7}), cache)
    other = tmp_path / "other"
    build_fixture(other, seed=9, train=120, validation=12, vocab_size=97, mean=40)
    with pytest.raises(checkpoint.CheckpointError, match="cache"):
        train(tmp_path / "run", config(), other, resume=True)
    train(tmp_path / "run", config(limits={"max_steps": 9}, intervals={"keep_last": 3}), cache, resume=True)
    assert final_state(tmp_path / "run")[1]["step"] == 9


def test_what_a_future_stage_must_carry_from_the_plateau(tmp_path, cache):
    """Not a certified resume: shows the state an approved stage transition would have to keep."""
    train(tmp_path / "run", config(limits={"max_steps": 14}), cache)
    state, _ = final_state(tmp_path / "run")
    longer = config(schedule={"total_steps": 40}, limits={"max_steps": 40})
    assert longer.schedule.lr(14, 3e-3) == state["schedule"]["next_lr"] == config().schedule.lr(14, 3e-3)
    extended = tmp_path / "more"
    build_fixture(extended, seed=9, train=200, validation=12, vocab_size=97, mean=40)
    stage = Trainer(RunDirectory(tmp_path / "stage"), longer, extended, "cpu", model_config=SMALL)
    stage._build()
    stage.model.load_state_dict(state["model"])
    stage.optimizer.load_state_dict(state["optimizer"])
    stage.counters = dict(state["counters"])
    torch.set_rng_state(state["rng"]["torch"])
    carried = stage.state()
    same(state["model"], carried["model"])
    same(state["optimizer"], carried["optimizer"])
    assert torch.equal(carried["rng"]["torch"], state["rng"]["torch"])
    assert carried["counters"]["step"] == 14 and carried["schedule"]["next_lr"] == 3e-3
    assert carried["sampler"]["cursor"] == 0 and carried["sampler"]["plan_sha256"] != state["sampler"]["plan_sha256"]


def test_decayed_state_cannot_silently_return_to_the_plateau(tmp_path, cache):
    train(tmp_path / "run", config(), cache)
    longer = config(schedule={"total_steps": 40})
    assert longer.schedule.lr(20, 3e-3) == 3e-3 > final_state(tmp_path / "run")[0]["schedule"]["next_lr"]
    with pytest.raises(checkpoint.CheckpointError, match="total_steps"):
        train(tmp_path / "run", longer, cache, resume=True)


def test_predicted_counters_equal_the_engine_counters(tmp_path, cache):
    offsets = np.fromfile(cache / "train.offsets.bin", dtype="<u8").astype(np.int64)
    lengths = g.fragment_lengths(np.diff(offsets) - 2, context=16)
    assert np.array_equal(lengths, FragmentSet(cache, "train", 16).lengths)
    predicted = g.schedule_counters(lengths, 11, 4, microbatch=3, accumulation=2, pad_multiple=4, context=16)
    n = predicted["updates"]
    trainer = train(tmp_path / "run", config(schedule={"total_steps": n}, limits={"max_steps": n},
                                             intervals={"checkpoint_every": 1000}), cache)
    assert trainer.counters["input_tokens"] == predicted["input_tokens"]
    assert trainer.counters["targets"] == predicted["targets"]


def test_gen02_recipe_is_what_the_report_states():
    recipe = TrainConfig.load(CODE / "configs/train/gen02-500m.json")
    admission = json.loads((HERE / "admission.json").read_text())
    assert recipe.limits.max_steps == recipe.schedule.total_steps == admission["counters"]["updates"]
    assert recipe.schedule.kind == "wsd" and recipe.schedule.total_steps - recipe.schedule.decay_steps == L.PLATEAU_END
    assert L.PLATEAU_END % recipe.intervals.checkpoint_every == 0
    assert recipe.schedule.lr(L.PLATEAU_END, recipe.optimizer.lr) == recipe.optimizer.lr == 3e-4
    assert "schedule" in recipe.resume_critical()
    assert L.target_steps(0, 72525) == 65000 and L.target_steps(65000, 72525) == 72525


def test_opening_gate_is_a_shorter_leg_of_the_same_run():
    assert L.target_steps(0, 72525, 1000) == 1000
    for step, until in ((1000, 1000), (0, 70000)):
        with pytest.raises(L.Refused):
            L.target_steps(step, 72525, until)
    with pytest.raises(L.Refused):
        L.main(["evaluate-final"])


def test_cache_builder_refuses_before_reading_documents(monkeypatch, tmp_path):
    import build_gen02_cache as b

    monkeypatch.setattr(g, "APPROVAL", tmp_path / "absent.json")
    monkeypatch.setattr(g, "real_components", lambda: pytest.fail("read before the approval"))
    with pytest.raises(g.Refused, match="no owner approval"):
        b.main()


def test_preflight_lists_every_missing_authorization():
    found = " ".join(L.blockers())
    for name in ("autorizacion", "presupuesto", "codigo publicado", "recibo de corpus", "telemetria"):
        assert name in found
    assert "archivos fijados" not in found and "cache segun admision" not in found
    assert "has not been built" not in found


def test_corpus_weight_updates_stay_unauthorized():
    from llm_lab.train.authorization import require_corpus_authorization

    with pytest.raises(ValueError, match="not authorized"):
        require_corpus_authorization({"kind": "corpus", "provenance": {"dataset_id": "DATASET-0003-R2/GEN-02-500M"}}, "x" * 64)


# ---------------------------------------------------------------- launcher

def record(tmp_path, **changes):
    value = {"owner_statement": "fixture", "issue_cap_s": 40000, "phase_cap_s": 20000, "commit": "c",
             "corpus_receipt": "r", "cache_manifest_sha256": "m", "config_sha256": L.p3b.sha(L.CONFIG),
             "reference_decision_sha256": "d", **changes}
    path = tmp_path / "auth.json"
    path.write_text(json.dumps(value))
    return path


@pytest.mark.parametrize("changes", [{"owner_statement": ""}, {"config_sha256": "0"},
                                     {"phase_cap_s": 50000}, {"commit": None}])
def test_launcher_refuses_incomplete_authorizations(tmp_path, changes):
    assert L.authorization(record(tmp_path))["issue_cap_s"] == 40000
    with pytest.raises(L.Refused):
        L.authorization(record(tmp_path, **changes))
    with pytest.raises(L.Refused):
        L.authorization(tmp_path / "missing.json")


def test_budget_keeps_history_and_refuses_open_attempts(tmp_path):
    journal = tmp_path / "ledger.json"
    journal.write_text(json.dumps([{"stage": "old", "reserved": 100, "used": 12678.348}]))
    assert L.budget({"issue_cap_s": 36000, "phase_cap_s": 36000}, journal) == pytest.approx(23321.652)
    assert L.budget({"issue_cap_s": 36000, "phase_cap_s": 5000}, journal) == 5000
    with pytest.raises(L.Refused):
        L.session_seconds(600)
    index = L.ledger.reserve(journal, "x", 100)
    with pytest.raises(L.Refused, match="never closed"):
        L.budget({"issue_cap_s": 36000, "phase_cap_s": 5000}, journal)
    L.ledger.close(journal, index, 1)


def test_unsafe_telemetry_stops_the_supervised_process_and_charges_it(tmp_path, monkeypatch):
    journal = tmp_path / "ledger.json"
    journal.write_text("[]")
    L.budget({"issue_cap_s": 36000, "phase_cap_s": 36000}, journal)
    run = RunDirectory(tmp_path / "run")
    run.path.mkdir()
    monkeypatch.setattr(L.p3b, "CHECKOUT", tmp_path)
    wait = ("import pathlib,sys,time\n"
            "while not (pathlib.Path(sys.argv[1])/'stop.request').exists(): time.sleep(0.05)\n")
    outcome = L.p3b.supervise([sys.executable, "-c", wait, str(run.path)], dict(os.environ), "fixture", 600,
                              tmp_path / "no-telemetry.csv", run=run, journal=journal, poll=0.2)
    assert outcome == {"returncode": 0, "supervisor_reason": "telemetry_unavailable"}
    assert "used" in json.loads(journal.read_text())[0]


def test_engine_accepts_the_lease_and_stops_without_it(tmp_path):
    child = ("import sys,types,pathlib\nfrom llm_lab.train.engine import Trainer\n"
             "fake=types.SimpleNamespace(manifest={'provenance':{}},run=types.SimpleNamespace(path=pathlib.Path(sys.argv[1])))\n"
             "print(Trainer.supervisor_reason(fake))\n")
    lease = tmp_path / "lease.json"
    env = {**os.environ, "LLM_LAB_SUPERVISOR_LEASE": str(lease)}

    def ask():
        return subprocess.run([sys.executable, "-B", "-c", child, str(tmp_path)], env=env, check=True,
                              capture_output=True, text=True).stdout.strip()

    with L.Lease(lease, tmp_path, 120):
        assert ask() == "None"
    assert ask() == "supervisor_unavailable"


def test_interruptions_are_appended(tmp_path):
    L.record_interruption({"reason": "a"}, tmp_path / "log")
    L.record_interruption({"reason": "b"}, tmp_path / "log")
    assert len((tmp_path / "log").read_text().splitlines()) == 2


def test_gpu_actions_need_the_explicit_flag():
    with pytest.raises(L.Refused, match="owner-authorized-p7"):
        L.main(["train", "--telemetry", "x"])
