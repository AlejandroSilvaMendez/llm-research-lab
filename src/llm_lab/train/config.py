"""Declarative training configuration with strict validation."""

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from .schedules import learning_rate

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1


def _positive_int(name, value, *, allow_none=False, minimum=1):
    if allow_none and value is None:
        return
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(name, value, *, low=0.0, high=math.inf, low_open=False):
    valid = type(value) in (int, float) and math.isfinite(value) and low <= value <= high
    if not valid or (low_open and value == low):
        raise ValueError(f"{name} is out of range")


@dataclass(frozen=True)
class Optimizer:
    lr: float
    betas: tuple
    eps: float
    weight_decay: float

    def __post_init__(self):
        object.__setattr__(self, "betas", tuple(self.betas))
        _number("lr", self.lr, low_open=True)
        _number("eps", self.eps, low_open=True)
        _number("weight_decay", self.weight_decay)
        if len(self.betas) != 2:
            raise ValueError("betas needs two values")
        for beta in self.betas:
            _number("beta", beta, high=0.999999)


@dataclass(frozen=True)
class Schedule:
    """Learning-rate configuration. The step counts optimizer updates."""

    warmup_steps: int
    total_steps: int
    min_lr: float
    stage_start: int = 0
    start_lr: float = 0.0
    kind: str = "cosine"
    decay_steps: int = 0

    def __post_init__(self):
        _positive_int("warmup_steps", self.warmup_steps, minimum=0)
        _positive_int("total_steps", self.total_steps)
        _number("min_lr", self.min_lr)
        _positive_int("stage_start", self.stage_start, minimum=0)
        _number("start_lr", self.start_lr)
        _positive_int("decay_steps", self.decay_steps, minimum=0)
        if self.kind not in {"cosine", "wsd", "constant"}:
            raise ValueError("Unknown learning rate schedule")
        if self.warmup_steps >= self.total_steps:
            raise ValueError("warmup_steps must be smaller than total_steps")
        if self.kind == "wsd":
            if not 0 < self.decay_steps <= self.total_steps - self.warmup_steps:
                raise ValueError("WSD decay must fit after warmup")
        elif self.decay_steps:
            raise ValueError("decay_steps is only used by WSD")
        if self.kind == "constant" and (self.warmup_steps or self.start_lr):
            raise ValueError("Constant learning rate has no warmup")

    def lr(self, step, peak):
        """Learning rate for the update that follows `step` completed updates."""
        return learning_rate(self, step, peak)


@dataclass(frozen=True)
class Batching:
    pool_batches: int
    pad_multiple: int

    def __post_init__(self):
        _positive_int("pool_batches", self.pool_batches, minimum=0)
        _positive_int("pad_multiple", self.pad_multiple)


@dataclass(frozen=True)
class Limits:
    max_steps: int
    max_input_tokens: int | None
    max_seconds: float | None

    def __post_init__(self):
        _positive_int("max_steps", self.max_steps)
        _positive_int("max_input_tokens", self.max_input_tokens, allow_none=True)
        if self.max_seconds is not None:
            _number("max_seconds", self.max_seconds, low_open=True)


@dataclass(frozen=True)
class Intervals:
    log_every: int
    eval_every: int
    eval_batches: int | None
    checkpoint_every: int
    keep_last: int

    def __post_init__(self):
        _positive_int("log_every", self.log_every)
        _positive_int("eval_every", self.eval_every, minimum=0)
        _positive_int("eval_batches", self.eval_batches, allow_none=True)
        _positive_int("checkpoint_every", self.checkpoint_every)
        _positive_int("keep_last", self.keep_last, minimum=2)


@dataclass(frozen=True)
class Safety:
    vram_limit_gib: float
    min_free_disk_gib: float
    max_gpu_c: float
    require_telemetry: bool
    telemetry_stale_s: float

    def __post_init__(self):
        _number("vram_limit_gib", self.vram_limit_gib, low_open=True, high=15)
        _number("min_free_disk_gib", self.min_free_disk_gib)
        _number("max_gpu_c", self.max_gpu_c, low=40, high=95)
        _number("telemetry_stale_s", self.telemetry_stale_s, low_open=True)
        if type(self.require_telemetry) is not bool:
            raise ValueError("require_telemetry must be a boolean")


@dataclass(frozen=True)
class TrainConfig:
    schema_version: int
    name: str
    model_config: str
    seed: int
    precision: str
    microbatch: int
    accumulation: int
    grad_clip: float
    optimizer: Optimizer
    schedule: Schedule
    batching: Batching
    limits: Limits
    intervals: Intervals
    safety: Safety

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported training configuration schema")
        if not self.name or not isinstance(self.name, str):
            raise ValueError("name must be a nonempty string")
        _positive_int("seed", self.seed, minimum=0)
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("precision must be fp32 or bf16")
        _positive_int("microbatch", self.microbatch)
        _positive_int("accumulation", self.accumulation)
        _number("grad_clip", self.grad_clip, low_open=True)
        if self.schedule.min_lr > self.optimizer.lr:
            raise ValueError("schedule.min_lr cannot exceed the peak optimizer.lr")

    @classmethod
    def from_dict(cls, data):
        sections = {
            "optimizer": Optimizer,
            "schedule": Schedule,
            "batching": Batching,
            "limits": Limits,
            "intervals": Intervals,
            "safety": Safety,
        }
        expected = {field.name for field in fields(cls)}
        if set(data) != expected:
            raise ValueError(f"Configuration keys differ: {sorted(set(data) ^ expected)}")
        values = dict(data)
        for key, section in sections.items():
            values[key] = section(**data[key])
        return cls(**values)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        data = asdict(self)
        if self.schedule.stage_start == 0 and self.schedule.start_lr == 0:
            data["schedule"].pop("stage_start")
            data["schedule"].pop("start_lr")
        if self.schedule.kind == "cosine":
            data["schedule"].pop("kind")
        if self.schedule.decay_steps == 0:
            data["schedule"].pop("decay_steps")
        return json.loads(json.dumps(data))

    def with_limits(self, **changes):
        changes = {key: value for key, value in changes.items() if value is not None}
        return replace(self, limits=replace(self.limits, **changes))

    def resume_critical(self):
        """Fields that define the trajectory. Limits, intervals and safety may change."""
        data = self.to_dict()
        for key in ("name", "model_config", "limits", "intervals", "safety"):
            data.pop(key)
        return data
