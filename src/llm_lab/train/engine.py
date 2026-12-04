"""Optimizer steps, accumulation weighted by real targets, evaluation and safe termination."""

import errno
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from llm_lab.model import Decoder, DecoderConfig

from . import checkpoint
from .batching import FragmentSet, Sampler, evaluation_plan
from .cache import cache_identity, verify_cache
from .config import ROOT
from .control import PAUSE_REQUEST, STOP_REQUEST, RunDirectory, StopSignals, Thermal

GIB = 1024**3
GPU_NAME = "Radeon RX 9060 XT"
# Requested terminations leave a checkpoint and may be resumed.
COMPLETED = ("max_steps", "max_input_tokens", "max_seconds")
PACKAGE = Path(__file__).resolve().parents[1]
# Source files whose behavior defines the optimization trajectory. A resumed run must use the
# same code unless the operator accepts the change explicitly.
TRAJECTORY_SOURCES = (
    "model/config.py",
    "model/decoder.py",
    "train/batching.py",
    "train/config.py",
    "train/engine.py",
    "train/schedules.py",
)


class TrainingAbort(RuntimeError):
    """The run cannot continue. No checkpoint is written from the suspect state."""

    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class EvaluationInterrupted(RuntimeError):
    """A stop condition arrived during evaluation. The weights are intact and may be saved."""

    def __init__(self, reason):
        super().__init__(f"evaluation interrupted: {reason}")
        self.reason = reason


def code_identity():
    state = hashlib.sha256()
    for name in TRAJECTORY_SOURCES:
        state.update(name.encode("ascii") + b"\0")
        state.update((PACKAGE / name).read_bytes())
        state.update(b"\0")
    return {"trajectory_sha256": state.hexdigest()}


def git_provenance():
    """Informational: the checkout that wrote a checkpoint. Not part of compatibility."""

    def git(*command):
        return subprocess.run(
            ["git", *command], cwd=PACKAGE, capture_output=True, text=True, timeout=10
        )

    try:
        commit = git("rev-parse", "HEAD")
        status = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}
    if commit.returncode:
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit.stdout.strip(), "git_dirty": bool(status.stdout.strip())}


def non_finite_tensors(named):
    """Names of floating tensors that contain NaN or infinity."""
    return [
        name
        for name, tensor in named
        if torch.is_tensor(tensor)
        and tensor.is_floating_point()
        and not bool(torch.isfinite(tensor).all())
    ]


def optimizer_tensors(state):
    for index, entry in state.items():
        for key, value in entry.items():
            yield f"optimizer.{index}.{key}", value


def select_device(name, vram_limit_gib):
    """Explicit device selection. A GPU request never falls back to CPU."""
    if name == "cpu":
        torch.use_deterministic_algorithms(True)
        return torch.device("cpu")
    if name != "gpu":
        raise ValueError("device must be gpu or cpu")
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("GPU requested but no HIP device is available; refusing CPU fallback")
    matches = [
        index
        for index in range(torch.cuda.device_count())
        if GPU_NAME in torch.cuda.get_device_name(index)
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {GPU_NAME}")
    device = torch.device("cuda", matches[0])
    torch.cuda.set_device(device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, vram_limit_gib * GIB / total), device)
    return device


def autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16)


def parameter_groups(model, weight_decay):
    """Decay matrices (projections and the tied embedding). Never decay RMSNorm scales."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    plain = [p for p in model.parameters() if p.ndim < 2]
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": plain, "weight_decay": 0.0},
    ]


def accumulated_backward(model, batches, device, precision):
    """Backward the target-weighted mean over several microbatches.

    `batches` holds (ids, target_count). Each microbatch mean is rescaled by its share of all
    targets in the step, so the result equals the mean over one combined batch.
    """
    total = sum(count for _, count in batches)
    if total <= 0:
        raise TrainingAbort("empty_step", "the optimizer step has no targets")
    loss_sum = 0.0
    for ids, count in batches:
        tensor = torch.from_numpy(ids).to(device)
        with autocast(device, precision):
            output = model(tensor, compute_loss=True)
        if output.target_count.item() != count:
            raise TrainingAbort("target_mismatch", "model and batch plan disagree on targets")
        value = output.loss.item()
        if not math.isfinite(value):
            raise TrainingAbort("non_finite_loss", f"loss={value}")
        (output.loss * (count / total)).backward()
        loss_sum += value * count
    return loss_sum / total, total


def perplexity(loss):
    return math.exp(loss) if math.isfinite(loss) and loss < 700 else None


@torch.inference_mode()
def evaluate(model, fragments, plan, device, precision, pad_multiple, guard=None):
    """Target-weighted validation loss. `guard()` runs before every batch; a reason stops it."""
    was_training = model.training
    model.eval()
    loss_sum = targets = inputs = 0
    started = time.perf_counter()
    for indices in plan:
        reason = guard() if guard else None
        if reason:
            model.train(was_training)
            raise EvaluationInterrupted(reason)
        ids = torch.from_numpy(fragments.collate(indices, pad_multiple)).to(device)
        with autocast(device, precision):
            output = model(ids, compute_loss=True)
        count = output.target_count.item()
        value = output.loss.item()
        if not math.isfinite(value):
            raise TrainingAbort("non_finite_eval_loss", f"loss={value}")
        loss_sum += value * count
        targets += count
        inputs += int(fragments.lengths[indices].sum())
    model.train(was_training)
    loss = loss_sum / targets
    return {
        "loss": loss,
        "perplexity": perplexity(loss),
        "targets": targets,
        "input_tokens": inputs,
        "batches": len(plan),
        "seconds": time.perf_counter() - started,
    }


class Trainer:
    def __init__(
        self,
        run,
        config,
        cache,
        device_name,
        *,
        telemetry=None,
        model_config=None,
        allow_code_change=False,
    ):
        self.run = run if isinstance(run, RunDirectory) else RunDirectory(run)
        self.config = config
        self.cache = Path(cache)
        self.device_name = device_name
        self.allow_code_change = allow_code_change
        self.provenance = git_provenance()
        self.model_config = model_config or DecoderConfig.from_json(ROOT / config.model_config)
        self.manifest = verify_cache(self.cache)
        if self.manifest["vocab_size"] != self.model_config.vocab_size:
            raise ValueError("Cache and model vocabularies differ")
        if self.manifest["kind"] == "corpus":
            provenance = self.manifest["provenance"]
            if provenance["tokenizer_sha256"] != self.model_config.tokenizer_sha256:
                raise ValueError("Cache was built with a different tokenizer")
        self.device = select_device(device_name, config.safety.vram_limit_gib)
        self.thermal = Thermal(
            telemetry,
            config.safety.max_gpu_c,
            config.safety.require_telemetry and self.device.type == "cuda",
            config.safety.telemetry_stale_s,
        )
        context = self.model_config.max_context
        self.train_set = FragmentSet(self.cache, "train", context)
        self.validation_set = FragmentSet(self.cache, "validation", context)

    def fingerprint(self):
        model = {name: getattr(self.model_config, name) for name in self.model_config.__slots__}
        return {
            "model": model,
            "training": self.config.resume_critical(),
            "cache": cache_identity(self.manifest),
            "device_type": self.device.type,
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
            "code": code_identity(),
        }

    def _build(self):
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        self.model = Decoder(self.model_config, device=self.device).train()
        settings = self.config.optimizer
        self.optimizer = torch.optim.AdamW(
            parameter_groups(self.model, settings.weight_decay),
            lr=settings.lr,
            betas=settings.betas,
            eps=settings.eps,
            foreach=False,
        )
        self.counters = {
            "step": 0,
            "microbatches": 0,
            "input_tokens": 0,
            "targets": 0,
            "train_seconds": 0.0,
        }
        self.sampler = self._sampler(None)

    def _sampler(self, state):
        return Sampler(
            self.train_set,
            self.config.microbatch,
            self.config.seed,
            self.config.batching.pool_batches,
            state,
        )

    def state(self):
        rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if self.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(self.device)
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "schedule": {
                "completed_steps": self.counters["step"],
                "next_lr": self.config.schedule.lr(self.counters["step"], self.config.optimizer.lr),
            },
            "sampler": self.sampler.state(),
            "counters": dict(self.counters),
            "rng": rng,
            "config": self.config.to_dict(),
        }

    def restore(self, state):
        suspect = non_finite_tensors(state["model"].items()) + non_finite_tensors(
            optimizer_tensors(state["optimizer"]["state"])
        )
        if suspect:
            raise checkpoint.CheckpointError(f"Checkpoint holds non-finite values: {suspect[:5]}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.counters = dict(state["counters"])
        if state["schedule"]["completed_steps"] != self.counters["step"]:
            raise checkpoint.CheckpointError("Scheduler and step counter disagree")
        self.sampler = self._sampler(state["sampler"])
        random.setstate(state["rng"]["python"])
        torch.set_rng_state(state["rng"]["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["rng"]["cuda"], self.device)

    def save(self, reason):
        # A checkpoint is a trusted resume point, so a suspect state must never become one.
        suspect = non_finite_tensors(self.model.named_parameters()) + non_finite_tensors(
            optimizer_tensors(self.optimizer.state_dict()["state"])
        )
        if suspect:
            raise TrainingAbort("non_finite_state", f"refusing to checkpoint {suspect[:5]}")
        minimum = self.config.safety.min_free_disk_gib * GIB
        size = sum(p.numel() * p.element_size() for p in self.model.parameters()) * 3
        if shutil.disk_usage(self.run.path).free < minimum + 2 * size:
            raise TrainingAbort("disk_space", "free space below the reserve; last checkpoint kept")
        started = time.perf_counter()
        path = checkpoint.save(
            self.run.checkpoints,
            self.counters["step"],
            self.state(),
            self.fingerprint(),
            keep_last=self.config.intervals.keep_last,
            provenance=self.provenance,
        )
        self.run.event(
            "checkpoint",
            step=self.counters["step"],
            reason=reason,
            name=path.name,
            seconds=round(time.perf_counter() - started, 3),
        )

    def step(self):
        started = time.perf_counter()
        batches, inputs = [], 0
        for _ in range(self.config.accumulation):
            indices = self.sampler.next()
            ids = self.train_set.collate(indices, self.config.batching.pad_multiple)
            batches.append((ids, self.train_set.targets(indices)))
            inputs += int(self.train_set.lengths[indices].sum())
        read_seconds = time.perf_counter() - started
        self.optimizer.zero_grad(set_to_none=True)
        loss, targets = accumulated_backward(
            self.model, batches, self.device, self.config.precision
        )
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip).item()
        if not math.isfinite(norm):
            raise TrainingAbort("non_finite_gradient", f"norm={norm}")
        rate = self.config.schedule.lr(self.counters["step"], self.config.optimizer.lr)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        self.counters["step"] += 1
        self.counters["microbatches"] += len(batches)
        self.counters["input_tokens"] += inputs
        self.counters["targets"] += targets
        self.counters["train_seconds"] += elapsed
        positions = sum(ids.size for ids, _ in batches)
        return {
            "step": self.counters["step"],
            "loss": loss,
            "grad_norm": norm,
            "lr": rate,
            "targets": targets,
            "input_tokens": inputs,
            "padding_fraction": 1 - inputs / positions,
            "read_seconds": read_seconds,
            "seconds": elapsed,
            "epoch": self.sampler.epoch,
            "cursor": self.sampler.cursor,
        }

    def run_evaluation(self, signals):
        plan = evaluation_plan(
            self.validation_set,
            self.config.microbatch,
            self.config.seed,
            self.config.intervals.eval_batches,
        )
        return evaluate(
            self.model,
            self.validation_set,
            plan,
            self.device,
            self.config.precision,
            self.config.batching.pad_multiple,
            guard=lambda: self.interruption(signals),
        )

    def supervisor_reason(self):
        """GEN-01 runs and their probes fail closed if the supervisor disappears."""
        path = os.environ.get("LLM_LAB_SUPERVISOR_LEASE", os.environ.get("LLM_LAB_GEN01_LEASE"))
        required = self.manifest["provenance"].get("dataset_id") == "DATASET-0002"
        if not required and path is None:
            return None
        try:
            lease = json.loads(Path(path).read_text())
            remaining = lease["deadline"] - time.time()
            age = time.clock_gettime(time.CLOCK_BOOTTIME) - lease["heartbeat"]
            if lease["run"] != str(self.run.path) or lease["parent"] != os.getppid():
                return "supervisor_identity"
            if not 0 <= age <= 8:
                return "supervisor_lost"
            if not remaining > 0:
                return "supervisor_deadline"
        except (OSError, ValueError, TypeError, KeyError):
            return "supervisor_unavailable"
        return None

    def interruption(self, signals):
        """Stop conditions that also apply inside an evaluation: requests, signals, heat."""
        if signals.received:
            return f"signal_{signals.received}"
        if self.run.requested(STOP_REQUEST):
            return "stop_request"
        return self.supervisor_reason() or self.thermal.check()[0]

    def stop_reason(self, signals, session_started):
        limits = self.config.limits
        if signals.received:
            return f"signal_{signals.received}"
        if self.run.requested(STOP_REQUEST):
            return "stop_request"
        if self.counters["step"] >= limits.max_steps:
            return "max_steps"
        if (
            limits.max_input_tokens is not None
            and self.counters["input_tokens"] >= limits.max_input_tokens
        ):
            return "max_input_tokens"
        if (
            limits.max_seconds is not None
            and time.monotonic() - session_started >= limits.max_seconds
        ):
            return "max_seconds"
        return self.supervisor_reason() or self.thermal.check()[0]

    def _pause(self, signals):
        """Idle at a step boundary, after a checkpoint, until the request is withdrawn."""
        self.save("pause")
        self.run.event("paused", step=self.counters["step"])
        while (
            self.run.requested(PAUSE_REQUEST)
            and not self.run.requested(STOP_REQUEST)
            and not signals.received
        ):
            self.run.status("paused", step=self.counters["step"])
            time.sleep(0.2)
        self.run.event("unpaused", step=self.counters["step"])

    def fit(self, *, resume):
        """Run until a limit or request. The caller must hold the run lock."""
        with StopSignals() as signals:
            try:
                return self._fit(resume, signals)
            except TrainingAbort as error:
                self._failed("aborted", error.reason, str(error))
                raise
            except torch.cuda.OutOfMemoryError as error:
                self._failed("aborted", "out_of_memory", str(error))
                raise
            except OSError as error:
                reason = "disk_full" if error.errno == errno.ENOSPC else "os_error"
                self._failed("failed", reason, str(error))
                raise
            except BaseException as error:
                self._failed("failed", type(error).__name__, str(error))
                raise

    def _failed(self, state, reason, detail):
        step = getattr(self, "counters", {}).get("step")
        self.run.event(state, reason=reason, detail=detail[:500], step=step)
        self.run.status(state, reason=reason, step=step)

    def _fit(self, resume, signals):
        self.run.status("starting")
        self._build()
        if resume:
            path, manifest, rejected = checkpoint.latest(self.run.checkpoints)
            expected = self.fingerprint()
            stored = manifest["fingerprint"].get("code")
            if self.allow_code_change and stored != expected["code"]:
                self.run.event(
                    "code_changed",
                    checkpoint=path.name,
                    stored=stored,
                    current=expected["code"],
                    stored_provenance=manifest.get("provenance"),
                )
                expected["code"] = stored
            state = checkpoint.load(path, expected)
            self.restore(state)
            for bad, reason in rejected:
                moved = checkpoint.quarantine(bad)
                self.run.event("checkpoint_rejected", reason=reason, moved_to=moved.name)
        elif checkpoint.listing(self.run.checkpoints):
            raise ValueError("Run already has checkpoints; use resume")
        blocked = self.supervisor_reason() or self.thermal.check()[0]
        if blocked:
            raise TrainingAbort(blocked, "refusing to start")
        self.run.event(
            "resumed" if resume else "started",
            step=self.counters["step"],
            device=str(self.device),
            python=platform.python_version(),
            torch=str(torch.__version__),
            train_fragments=len(self.train_set),
            batches_per_epoch=len(self.sampler.plan),
        )
        if not resume:
            self.save("initial")
        self.run.status("running", step=self.counters["step"])
        session = time.monotonic()
        intervals = self.config.intervals
        while True:
            reason = self.stop_reason(signals, session)
            if reason:
                break
            if self.run.requested(PAUSE_REQUEST):
                self._pause(signals)
                continue
            metrics = self.step()
            step = metrics["step"]
            if step % intervals.log_every == 0 or step == 1:
                extra = {}
                temperature = self.thermal.check()[1]
                if temperature is not None:
                    extra["gpu_c"] = temperature
                if self.device.type == "cuda":
                    extra["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
                self.run.event("step", **metrics, **extra)
            self.run.status("running", step=step, loss=metrics["loss"])
            stage_start = self.config.schedule.stage_start
            evaluate_now = intervals.eval_every and (
                (step - stage_start) % intervals.eval_every == 0
                or (stage_start and step == self.config.limits.max_steps)
            )
            if evaluate_now:
                try:
                    result = self.run_evaluation(signals)
                except EvaluationInterrupted as interrupted:
                    reason = interrupted.reason
                    self.run.event("evaluation_interrupted", step=step, reason=reason)
                    break
                self.run.event("evaluation", step=step, **result)
            if step % intervals.checkpoint_every == 0 or (stage_start and evaluate_now):
                self.save("interval")
        self.save(reason)
        state = "completed" if reason in COMPLETED else "stopped"
        self.run.event(state, reason=reason, **self.counters)
        self.run.status(state, reason=reason, step=self.counters["step"])
        self.run.clear(STOP_REQUEST)
        return reason
