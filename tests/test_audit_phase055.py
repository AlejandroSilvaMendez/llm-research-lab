"""FASE 05.5 audit: adversarial cases for thermal input, suspect state, evaluation and launch."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from test_training import (  # noqa: E402
    ROOT,
    SMALL,
    cache,  # noqa: F401  (module-scoped fixture)
    events,
    make_config,
    sample_line,
    trainer_for,
)

from llm_lab.train import checkpoint  # noqa: E402
from llm_lab.train.__main__ import main  # noqa: E402
from llm_lab.train.batching import FragmentSet, evaluation_plan  # noqa: E402
from llm_lab.train.control import RunDirectory, Thermal  # noqa: E402
from llm_lab.train.engine import (  # noqa: E402
    EvaluationInterrupted,
    TrainingAbort,
    code_identity,
    evaluate,
)

HEADER = "utc,temperature_c,fan_rpm,power_percent,memory_mhz\n"


# --- Thermal input -------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "0.0", "-12.0", "1.5"])
def test_implausible_temperatures_are_never_fresh(tmp_path, value):
    path = tmp_path / "gpu.csv"
    path.write_text(HEADER + sample_line(value))
    assert Thermal(path, 80, True, 30).check() == ("telemetry_unavailable", None)
    assert Thermal(path, 80, False, 30).check() == (None, None)


def test_an_invalid_newest_sample_does_not_hide_behind_an_old_one(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text(HEADER + sample_line(55.0, age=120) + sample_line("nan"))
    assert Thermal(path, 80, True, 30).check() == ("telemetry_unavailable", None)


def test_absurdly_hot_readings_still_stop(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text(HEADER + sample_line(1e6))
    assert Thermal(path, 80, True, 30).check() == ("thermal_limit", 1e6)


def test_partial_lines_are_ignored(tmp_path):
    path = tmp_path / "gpu.csv"
    good = sample_line(50.0)
    path.write_text(HEADER + good + good[:24])
    assert Thermal(path, 80, True, 30).check() == (None, 50.0)


def test_unreadable_telemetry_is_unavailable_not_a_crash(tmp_path, monkeypatch):
    path = tmp_path / "gpu.csv"
    path.write_text(HEADER + sample_line(50.0))

    def broken(*_args, **_kwargs):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(Path, "open", broken)
    assert Thermal(path, 80, True, 30).check() == ("telemetry_unavailable", None)


def test_telemetry_read_errors_stop_with_a_checkpoint(tmp_path, cache, monkeypatch):  # noqa: F811
    path = tmp_path / "gpu.csv"
    path.write_text(HEADER + sample_line(50.0))
    trainer = trainer_for(tmp_path / "r", cache, make_config(), telemetry=path)
    trainer.thermal.required = True  # CPU runs only require telemetry when asked to.
    original = trainer.step
    real_open = Path.open

    def failing_open(self, *args, **kwargs):
        if self == path:
            raise OSError(5, "Input/output error")
        return real_open(self, *args, **kwargs)

    def step():
        metrics = original()
        if metrics["step"] == 2:
            monkeypatch.setattr(Path, "open", failing_open)
        return metrics

    monkeypatch.setattr(trainer, "step", step)
    assert trainer.fit(resume=False) == "telemetry_unavailable"
    monkeypatch.undo()
    assert trainer.run.read_status()["state"] == "stopped"
    assert checkpoint.latest(trainer.run.checkpoints)[1]["step"] == 2


# --- Suspect state never becomes a valid checkpoint ---------------------------------------


@pytest.mark.parametrize("target", ["weights", "optimizer"])
def test_non_finite_state_is_never_checkpointed(tmp_path, cache, monkeypatch, target):  # noqa: F811
    config = make_config(intervals={"checkpoint_every": 2}, limits={"max_steps": 6})
    trainer = trainer_for(tmp_path / "r", cache, config)
    original = trainer.step

    def poisoned():
        metrics = original()
        if metrics["step"] == 2:
            with torch.no_grad():
                if target == "weights":
                    next(trainer.model.parameters())[0, 0] = float("nan")
                else:
                    state = next(iter(trainer.optimizer.state.values()))
                    state["exp_avg_sq"].view(-1)[0] = float("inf")
        return metrics

    monkeypatch.setattr(trainer, "step", poisoned)
    with pytest.raises(TrainingAbort, match="non_finite_state"):
        trainer.fit(resume=False)
    names = [path.name for path in checkpoint.listing(trainer.run.checkpoints)]
    assert names == ["step-000000000"]
    assert trainer.run.read_status()["reason"] == "non_finite_state"


def test_restoring_a_non_finite_checkpoint_is_refused(tmp_path, cache):  # noqa: F811
    config = make_config(limits={"max_steps": 2})
    trainer = trainer_for(tmp_path / "r", cache, config)
    trainer.fit(resume=False)
    state = trainer.state()
    state["model"][next(iter(state["model"]))].view(-1)[0] = float("nan")
    with pytest.raises(checkpoint.CheckpointError, match="non-finite"):
        trainer.restore(state)


# --- Evaluation honors stop, signals and thermal limits -----------------------------------


def test_evaluation_checks_the_guard_between_batches(cache):  # noqa: F811
    from llm_lab.model import Decoder

    fragments = FragmentSet(cache, "validation", SMALL.max_context)
    plan = evaluation_plan(fragments, 1, 3, None)
    assert len(plan) >= 3
    calls = []

    def guard():
        calls.append(1)
        return "thermal_limit" if len(calls) == 2 else None

    with pytest.raises(EvaluationInterrupted, match="thermal_limit"):
        evaluate(Decoder(SMALL), fragments, plan, torch.device("cpu"), "fp32", 4, guard=guard)
    assert len(calls) == 2


def test_heating_during_evaluation_stops_with_a_checkpoint(tmp_path, cache, monkeypatch):  # noqa: F811
    path = tmp_path / "gpu.csv"
    path.write_text(HEADER + sample_line(50.0))
    config = make_config(intervals={"eval_every": 4, "eval_batches": None})
    trainer = trainer_for(tmp_path / "r", cache, config, telemetry=path)
    original = trainer.run_evaluation

    def hot_evaluation(signals):
        path.write_text(HEADER + sample_line(90.0))
        return original(signals)

    monkeypatch.setattr(trainer, "run_evaluation", hot_evaluation)
    assert trainer.fit(resume=False) == "thermal_limit"
    assert checkpoint.latest(trainer.run.checkpoints)[1]["step"] == 4
    assert events(tmp_path / "r", "evaluation_interrupted")[0]["reason"] == "thermal_limit"
    assert not events(tmp_path / "r", "evaluation")


def write_run(tmp_path, cache):  # noqa: F811
    model = tmp_path / "model.json"
    model.write_text(json.dumps({name: getattr(SMALL, name) for name in SMALL.__slots__}))
    config = make_config(model_config=str(model), limits={"max_steps": 2})
    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps(config.to_dict()))
    directory = tmp_path / "run"
    assert main([
        "start", "--run-dir", str(directory), "--config", str(config_path),
        "--cache", str(cache), "--device", "cpu",
    ]) == 0  # fmt: skip
    return directory


def test_standalone_evaluation_refuses_an_active_run(tmp_path, cache, capsys):  # noqa: F811
    directory = write_run(tmp_path, cache)
    with RunDirectory(directory).lock():
        assert main(["evaluate", "--run-dir", str(directory), "--max-batches", "1"]) == 1
    assert "active" in capsys.readouterr().err
    assert main(["evaluate", "--run-dir", str(directory), "--max-batches", "1"]) == 0


def test_standalone_evaluation_honors_the_thermal_guard(tmp_path, cache, capsys):  # noqa: F811
    directory = write_run(tmp_path, cache)
    hot = tmp_path / "gpu.csv"
    hot.write_text(HEADER + sample_line(95.0))
    code = main([
        "evaluate", "--run-dir", str(directory), "--max-batches", "1", "--telemetry", str(hot),
    ])  # fmt: skip
    assert code == 1 and "thermal_limit" in capsys.readouterr().err


# --- Compatibility of code and configuration ----------------------------------------------


def test_resume_rejects_changed_trajectory_code(tmp_path, cache, monkeypatch):  # noqa: F811
    config = make_config(limits={"max_steps": 2})
    trainer_for(tmp_path / "r", cache, config).fit(resume=False)
    manifest = checkpoint.latest(tmp_path / "r" / "checkpoints")[1]
    assert manifest["fingerprint"]["code"] == code_identity()
    assert "git_commit" in manifest["provenance"]
    monkeypatch.setattr(
        "llm_lab.train.engine.code_identity", lambda: {"trajectory_sha256": "0" * 64}
    )
    with pytest.raises(checkpoint.CheckpointError, match="code.trajectory_sha256"):
        trainer_for(tmp_path / "r", cache, config.with_limits(max_steps=4)).fit(resume=True)
    allowed = trainer_for(
        tmp_path / "r", cache, config.with_limits(max_steps=4), allow_code_change=True
    )
    allowed.fit(resume=True)
    assert allowed.counters["step"] == 4
    assert events(tmp_path / "r", "code_changed")


def test_minimum_lr_cannot_exceed_the_peak():
    with pytest.raises(ValueError, match="min_lr"):
        make_config(schedule={"min_lr": 1.0})


def test_corpus_gpu_runs_require_telemetry():
    from llm_lab.train.__main__ import require_thermal_protection

    config = make_config(safety={"require_telemetry": False})
    with pytest.raises(ValueError, match="telemetry"):
        require_thermal_protection({"kind": "corpus"}, "gpu", config, "gpu.csv")
    protected = make_config(safety={"require_telemetry": True})
    with pytest.raises(ValueError, match="telemetry"):
        require_thermal_protection({"kind": "corpus"}, "gpu", protected, None)
    require_thermal_protection({"kind": "corpus"}, "gpu", protected, "gpu.csv")
    require_thermal_protection({"kind": "fixture"}, "gpu", config, None)
    require_thermal_protection({"kind": "corpus"}, "cpu", config, None)


# --- Launch race --------------------------------------------------------------------------


def environment():
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}


def test_concurrent_launches_start_exactly_one_trainer(tmp_path, cache):  # noqa: F811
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
    assert main([
        "start", "--run-dir", str(directory), "--config", str(config_path),
        "--cache", str(cache), "--device", "cpu", "--max-steps", "1",
    ]) == 0  # fmt: skip
    command = [sys.executable, "-m", "llm_lab.train", "resume", "--run-dir", str(directory),
               "--detach", "--max-steps", str(10**7)]  # fmt: skip
    launchers = [
        subprocess.Popen(
            command, cwd=ROOT, env=environment(), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
        )  # fmt: skip
        for _ in range(3)
    ]
    try:
        results = [launcher.communicate(timeout=120) for launcher in launchers]
        codes = [launcher.returncode for launcher in launchers]
        assert codes.count(0) == 1, (codes, results)
        reported = [json.loads(out)["pid"] for out, _ in results if out.strip().startswith("{")
                    and json.loads(out)["launched"]]  # fmt: skip
        status = run.read_status()
        assert status["alive"] and reported == [status["pid"]]
    finally:
        if run.active():
            os.kill(json.loads((directory / "process.json").read_text())["pid"], 9)
        deadline = time.monotonic() + 30
        while run.active() and time.monotonic() < deadline:
            time.sleep(0.05)
