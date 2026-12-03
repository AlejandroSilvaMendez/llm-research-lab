"""Stop criteria of the FASE 06 supervisor and the count baselines. Synthetic data only."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/train" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


supervisor = load("pretrain_supervisor")


def samples(value, seconds):
    return [(1000.0 + i, value) for i in range(seconds + 1)]


def test_sustained_heat_needs_a_covered_window():
    assert supervisor.sustained_heat([]) is None
    assert supervisor.sustained_heat(samples(79.0, 10)) is None
    assert supervisor.sustained_heat(samples(74.9, 40)) is None
    assert supervisor.sustained_heat(samples(75.0, 40)) == 75.0
    cooled = samples(78.0, 40) + [(1041.0 + i, 60.0) for i in range(35)]
    assert supervisor.sustained_heat(cooled) is None


def test_read_samples_filters_old_and_invalid_lines(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text(
        "utc,temperature_c,fan_rpm,power_percent,memory_mhz\n"
        "2020-01-01T00:00:00.0000000Z,99.0,0,0,0\n"
        "2026-01-01T00:00:00.0000000Z,50.5,0,0,0\n"
        "2026-01-01T00:00:01.0000000Z,nan,0,0,0\n"
        "2026-01-01T00:00:02.0000000Z,51"
    )
    assert [v for _, v in supervisor.read_samples(path, 1_700_000_000)] == [50.5]
    assert supervisor.read_samples(tmp_path / "missing.csv", 0) == []


def step_records(count, rate=60_000, loss=5.0, first=210):
    return [
        {"event": "step", "step": first + 10 * i, "loss": loss, "input_tokens": rate, "seconds": 1}
        for i in range(count)
    ]


def test_throughput_ignores_session_start_and_short_history():
    slow_start = step_records(2, rate=10)
    assert supervisor.slow_throughput(slow_start + step_records(19, rate=10)) is None
    assert supervisor.slow_throughput(slow_start + step_records(20)) is None
    assert supervisor.slow_throughput(slow_start + step_records(20, rate=29_000)) == 29_000


def test_loss_rise_compares_adjacent_windows_after_warmup():
    flat = step_records(20)
    assert supervisor.loss_rise(flat) is None
    jumped = step_records(10, loss=4.0) + step_records(10, loss=4.6, first=310)
    assert supervisor.loss_rise(jumped) == pytest.approx(0.6)
    warmup = step_records(10, loss=4.0, first=10) + step_records(10, loss=9.0, first=110)
    assert supervisor.loss_rise(warmup) is None


def evaluations(*pairs):
    return [{"step": step, "loss": loss} for step, loss in pairs]


def test_validation_verdicts():
    verdict = supervisor.validation_verdict
    assert verdict([], 7.4, 2275) is None
    assert verdict(evaluations((250, 8.0)), 7.4, 2275) is None
    assert verdict(evaluations((500, 7.5)), 7.4, 2275) == "validation_not_below_unigram"
    assert verdict(evaluations((500, 6.0)), 7.4, 2275) is None
    early = evaluations((1000, 5.0), (1250, 5.1), (1500, 5.2))
    assert verdict(early, 7.4, 2275) is None
    late = evaluations((2500, 4.0), (2750, 4.03), (3000, 4.06))
    assert verdict(late, 7.4, 2275) == "validation_rose_twice"
    once = evaluations((2500, 4.0), (2750, 3.9), (3000, 3.95))
    assert verdict(once, 7.4, 2275) is None


def test_curves_isolate_the_newest_session():
    events = [
        {"event": "started", "batches_per_epoch": 4549},
        *step_records(3),
        {"event": "resumed", "batches_per_epoch": 4549},
        *step_records(2),
    ]
    steps, _, session = supervisor.curves(events)
    assert (len(steps), len(session)) == (5, 2)
    assert supervisor.batches_per_epoch(events, 2) == 2275


class Rows:
    def __init__(self, rows):
        self.rows = [np.array(row) for row in rows]

    def __len__(self):
        return len(self.rows)

    def row(self, index):
        return self.rows[index]


def test_count_baselines_match_a_hand_computation():
    evaluator = load("evaluate_checkpoints")
    train = Rows([[1, 3, 2], [1, 3, 2]])
    result = evaluator.count_baselines(train, Rows([[1, 3]]), {"all": [0]}, 4)["all"]
    assert result["targets"] == 1
    assert result["unigram_add_one"] == pytest.approx(-math.log(3 / 8))
    assert result["bigram_add_one"] == pytest.approx(-math.log(3 / 6))
    assert evaluator.best_of([{"loss": 2.0, "step": 5}, {"loss": 1.0, "step": 9}])["step"] == 9


def test_phase06_configuration_retains_every_checkpoint():
    config = json.loads((ROOT / "configs/train/gen00-pretrain.json").read_text())
    intervals, limits = config["intervals"], config["limits"]
    regular = limits["max_steps"] // intervals["checkpoint_every"] + 1
    assert intervals["keep_last"] >= regular + 12
    assert config["safety"] == {
        "vram_limit_gib": 8,
        "min_free_disk_gib": 20,
        "max_gpu_c": 80,
        "require_telemetry": True,
        "telemetry_stale_s": 30,
    }


def test_sampler_launcher_stays_within_the_authorized_policy():
    launcher = (ROOT / "scripts/windows/start_gpu_sampler.ps1").read_text()
    assert "'-ExecutionPolicy', 'RemoteSigned'" in launcher
    assert "Bypass" not in launcher
    assert "Set-ExecutionPolicy" not in launcher
