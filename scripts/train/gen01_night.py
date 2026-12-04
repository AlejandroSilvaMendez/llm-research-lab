"""Run GEN-01 locally with a persistent budget and fail-closed thermal supervision."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from filelock import FileLock
from pretrain_supervisor import curves, read_events, read_samples

from llm_lab.train import checkpoint
from llm_lab.train.batching import FragmentSet, evaluation_plan
from llm_lab.train.cache import build_fixture, verify_cache
from llm_lab.train.control import RunDirectory, Thermal, utc_now, write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/train/GEN01-NIGHT"
CPU = 1024**3
# The Windows sampler supports six hours. Give it an hour for setup and closure.
BUDGET = 5 * 3600
LEASE = OUT / "lease.json"
LEDGER = OUT / "budget.json"


def load(path):
    return json.loads(path.read_text())


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def thermal_reason(csv):
    try:
        with Path(csv).open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 4096))
            tail = stream.read()
        fields = tail.split(b"\n")[-2].decode("ascii").strip().split(",")
        if len(fields) != 5 or not all(math.isfinite(float(v)) for v in fields[1:]):
            return "telemetry_unavailable"
    except (OSError, ValueError, IndexError):
        return "telemetry_unavailable"
    reason, _ = Thermal(csv, 80, True, 6).check()
    if reason:
        return reason
    samples = read_samples(csv, time.time() - 40)
    if not samples:
        return "telemetry_unavailable"
    end = samples[-1][0]
    recent = [(t, c) for t, c in samples if t >= end - 32]
    if any(c >= 80 for _, c in recent):
        return "thermal_limit"
    if recent[-1][0] - recent[0][0] >= 30 and statistics.fmean(c for _, c in recent) >= 75:
        return "sustained_heat"
    return None


def model_and_configs(probe=True):
    selection = load(OUT / "tokenizer-selection.json")
    model = load(ROOT / "configs/model/gen00.json")
    model.update(
        d_model=384,
        layers=8,
        heads=6,
        d_ff=1024,
        seed=20261204,
        vocab_size=selection["vocab_size"],
        tokenizer_sha256=selection["tokenizer_sha256"],
    )
    write_json_atomic(OUT / "model.json", model)
    cfg = load(ROOT / "configs/train/gen00-pretrain.json")
    cfg.update(
        name="gen01-night",
        seed=20261204,
        model_config=str(OUT / "model.json"),
        microbatch=8,
        accumulation=2,
    )
    cfg["safety"].update(vram_limit_gib=11, telemetry_stale_s=6)
    cfg["intervals"].update(log_every=10, eval_batches=24, keep_last=5)
    cfg["optimizer"]["lr"] = 0.0004
    if probe:
        cfg["limits"].update(max_steps=10000, max_seconds=180)
        cfg["intervals"].update(eval_every=0, checkpoint_every=100)
    else:
        cache = verify_cache(OUT / "cache")
        train = FragmentSet(OUT / "cache", "train", model["max_context"])
        steps = math.ceil(math.ceil(len(train) / cfg["microbatch"]) / cfg["accumulation"])
        gate = max(1, steps // 20)
        cfg["limits"].update(max_steps=steps, max_seconds=BUDGET, max_input_tokens=None)
        cfg["schedule"].update(warmup_steps=max(1, gate // 2), total_steps=steps)
        cfg["intervals"].update(eval_every=gate, checkpoint_every=min(150, gate))
        write_json_atomic(
            OUT / "plan.json",
            {
                "model": model,
                "parameters": model["vocab_size"] * 384
                + 8 * (4 * 384**2 + 3 * 384 * 1024 + 2 * 384)
                + 384,
                "train_content_tokens": cache["splits"]["train"]["content_tokens"],
                "train_targets": train.transitions,
                "planned_steps": steps,
                "unigram_gate_step": gate,
                "unigram": unigram(train, cfg, model["vocab_size"]),
                "epochs": 1,
                "budget_s": BUDGET,
            },
        )
    path = OUT / ("probe.json" if probe else "training.json")
    write_json_atomic(path, cfg)
    return path


def unigram(train, cfg, vocab):
    counts = np.ones(vocab, dtype=np.float64)
    for offset in range(0, len(train.ids), 2_000_000):
        chunk = train.ids[offset : offset + 2_000_000]
        counts += np.bincount(chunk, minlength=vocab)
    counts[1] = 1  # BOS is never a target.
    validation = FragmentSet(OUT / "cache", "validation", train.context)
    indices = np.concatenate(
        evaluation_plan(
            validation, cfg["microbatch"], cfg["seed"], cfg["intervals"]["eval_batches"]
        )
    )
    targets = np.concatenate([validation.row(i)[1:] for i in indices])
    return float(-np.log(counts[targets] / counts.sum()).mean())


def publish(run, label, reason=None):
    steps, vals, _ = curves(read_events(run.events_file))
    events = read_events(run.events_file)
    last = steps[-1] if steps else {}
    end = next((r for r in reversed(events) if r["event"] in {"completed", "stopped"}), {})
    ckpt = next((r["name"] for r in reversed(events) if r["event"] == "checkpoint"), None)
    plan = load(OUT / "plan.json")
    if ckpt is None and "start_step" in plan:
        ckpt = checkpoint.name_for(plan.get("checkpoint_seed_step", plan["start_step"]))
    sealed = {}
    if ckpt:
        sealed = load(run.checkpoints / ckpt / "manifest.json")["counters"]
    if sealed.get("step", 0) > end.get("step", 0):
        end = sealed
    later = [r for r in steps if r["step"] > sealed.get("step", 0)]
    payload = {
        "state": label,
        "reason": reason,
        "updated_utc": utc_now(),
        "trainer": run.read_status(),
        "plan": plan,
        "tokens_processed": (end or sealed).get("input_tokens")
        if label != "training"
        else sealed.get("input_tokens", 0) + sum(r["input_tokens"] for r in later),
        "tokens_running_lower_bound": label == "training",
        "checkpoint_tokens": sealed.get("input_tokens"),
        "training_seconds": (end or sealed).get("train_seconds")
        if label != "training"
        else sealed.get("train_seconds", 0) + sum(r["seconds"] for r in later),
        "training_loss": [dict(step=r["step"], loss=r["loss"]) for r in steps],
        "validation_loss": [dict(step=r["step"], loss=r["loss"]) for r in vals],
        "recent_tokens_s": last["input_tokens"] / last["seconds"] if last else None,
        "peak_reserved_gib": max((r.get("peak_reserved_bytes", 0) for r in steps), default=0) / CPU,
        "max_logged_gpu_c": max((r["gpu_c"] for r in steps if "gpu_c" in r), default=None),
        "latest_checkpoint": ckpt,
        "budget": load(LEDGER),
    }
    if "start_step" in plan:
        step = payload["trainer"].get("step") or plan["start_step"]
        payload["epochs_completed"] = step // plan["start_step"]
        payload["epochs_completed_additional"] = payload["epochs_completed"] - 1
        payload["epoch_progress"] = step / plan["start_step"]
        payload["validation_loss"] = [
            {key: r[key] for key in ("step", "loss", "perplexity", "targets")} for r in vals
        ]
        payload["best_checkpoint"] = load(OUT / "best.json")
        payload["baseline_validation"] = load(OUT / "baseline.json")["validation"]
        payload["budget_limits"] = load(OUT / "budget-limits.json")
    write_json_atomic(OUT / "report.json", payload)


def segment(
    run,
    config,
    cache,
    csv,
    seconds,
    *,
    resume=False,
    device="gpu",
    production=False,
    min_speed=0,
    lose_heartbeat=False,
    review=None,
):
    ledger = load(LEDGER) if LEDGER.exists() else []
    spent = sum(x.get("seconds", x["reserve"]) for x in ledger)
    seconds = min(seconds, BUDGET - spent - 45)
    if seconds <= 5:
        return "budget_exhausted"
    entry = {
        "utc": utc_now(),
        "attempt": len(ledger) + 1,
        "run": run.path.name,
        "reserve": seconds + 45,
    }
    ledger.append(entry)
    write_json_atomic(LEDGER, ledger)
    start_clock, start_wall = clock(), time.time()
    deadline = start_wall + seconds + 30

    def renew():
        write_json_atomic(
            LEASE,
            {
                "run": str(run.path),
                "parent": os.getpid(),
                "deadline": deadline,
                "heartbeat": clock(),
            },
        )

    renew()
    args = [
        "resume" if resume else "start",
        "--run-dir",
        str(run.path),
        "--max-seconds",
        str(seconds),
    ]
    if not resume:
        args += ["--config", str(config), "--cache", str(cache), "--device", device]
        if production:
            args += ["--authorize-corpus-training", "GEN-01-NIGHT"]
    if csv:
        args += ["--telemetry", csv]
    run.path.mkdir(parents=True, exist_ok=True)
    process = None
    reason = None
    try:
        with run.console.open("ab") as log:
            process = subprocess.Popen(
                [str(ROOT / "scripts/linux/train.sh"), *args],
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "LLM_LAB_GEN01_LEASE": str(LEASE), "OMP_NUM_THREADS": "2"},
            )
            loss_clock = None
            start_records = len(read_events(run.events_file))
            changed = clock()
            last_stamp = None
            while process.poll() is None:
                if loss_clock is None:
                    renew()
                status = run.read_status()
                stamp = status.get("updated_utc")
                if stamp != last_stamp:
                    changed, last_stamp = clock(), stamp
                if lose_heartbeat and status.get("step", 0) >= 2 and loss_clock is None:
                    loss_clock = clock()
                if csv:
                    reason = reason or thermal_reason(csv)
                if clock() - changed > 50 or clock() - start_clock > seconds + 30:
                    reason = reason or "trainer_stalled_or_deadline"
                if production:
                    records = read_events(run.events_file)
                    _, vals, session = curves(records)
                    recent = [e for e in records[start_records:] if e["event"] == "step"]
                    plan = load(OUT / "plan.json")
                    gate = next((v for v in vals if v["step"] == plan["unigram_gate_step"]), None)
                    if gate and gate["loss"] >= plan["unigram"]:
                        reason = reason or "validation_not_below_unigram"
                    if len(recent) >= 22:
                        window = recent[-20:]
                        speed = sum(r["input_tokens"] for r in window) / sum(
                            r["seconds"] for r in window
                        )
                        if speed < min_speed:
                            reason = reason or "low_throughput"
                    publish(run, "training", reason)
                if review is not None:
                    reason = reason or review()
                if reason:
                    run.request("stop.request")
                    if clock() - changed > 65 or clock() - start_clock > seconds + 42:
                        process.kill()
                time.sleep(1)
        terminal = run.read_status()
        if process.returncode:
            return reason or terminal.get("reason") or "trainer_error"
        latest, _, rejected = checkpoint.latest(run.checkpoints)
        if rejected:
            return "checkpoint_invalid"
        checkpoint.verify(latest)
        if review is not None:
            reason = reason or review()
        if lose_heartbeat:
            return terminal.get("reason")
        return reason or terminal.get("reason") or "missing_terminal_reason"
    finally:
        if process is not None and process.poll() is None:
            run.request("stop.request")
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        entry["seconds"] = round(max(clock() - start_clock, time.time() - start_wall), 3)
        write_json_atomic(LEDGER, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cpu-test", "gpu-test", "train"))
    parser.add_argument("--telemetry")
    parser.add_argument(
        "--resume-reviewed",
        action="store_true",
        help="resume a locally reviewed interruption using the original budget",
    )
    args = parser.parse_args()
    with FileLock(str(OUT / "supervisor.lock"), timeout=0):
        probe = model_and_configs()
        cfg = load(probe)
        fixture = OUT / "fixture"
        if not fixture.exists():
            build_fixture(fixture, train=256, validation=32, mean=475, vocab_size=cfg_vocab())
        if args.action == "cpu-test":
            cfg.update(precision="fp32", microbatch=1, accumulation=1)
            cp = OUT / "cpu-config.json"
            write_json_atomic(cp, cfg)
            run = RunDirectory(OUT / "cpu-probe")
            verdict = segment(run, cp, fixture, None, 100, device="cpu", lose_heartbeat=True)
            print("CPU heartbeat loss:", verdict, flush=True)
            if verdict != "supervisor_lost":
                return 2
            verdict = segment(run, cp, fixture, None, 8, resume=True, device="cpu")
            print("CPU checkpoint resume:", verdict, flush=True)
            if verdict != "max_seconds":
                return 2
            write_json_atomic(
                OUT / "cpu-tested.json", {"heartbeat": "supervisor_lost", "resume": "max_seconds"}
            )
            return 0
        if not args.telemetry or thermal_reason(args.telemetry):
            raise ValueError("Fresh thermal telemetry is required")
        load(OUT / "cpu-tested.json")
        if args.action == "gpu-test":
            run = RunDirectory(OUT / "gpu-probe")
            for resume, seconds in ((False, 45), (True, 20)):
                verdict = segment(run, probe, fixture, args.telemetry, seconds, resume=resume)
                if verdict != "max_seconds":
                    raise ValueError(f"GPU probe stopped: {verdict}")
            _, _, session = curves(read_events(run.events_file))
            recent = session[1:]
            speed = sum(r["input_tokens"] for r in recent) / sum(r["seconds"] for r in recent)
            if speed < 7000:
                raise ValueError(f"GPU benchmark below 7000 tokens/s: {speed}")
            write_json_atomic(
                OUT / "gpu-tested.json",
                {
                    "bf16": True,
                    "input_tokens_s": speed,
                    "peak_reserved_gib": max(r["peak_reserved_bytes"] for r in recent) / CPU,
                },
            )
            return 0
        test = load(OUT / "gpu-tested.json")
        run = RunDirectory(OUT / "run")
        if run.run_file.exists():
            if not args.resume_reviewed:
                raise ValueError("Existing training requires review before a new attempt")
            if run.active():
                raise ValueError("Training already active")
            status = run.read_status()
            recoverable = {
                "max_seconds",
                "stop_request",
                "thermal_limit",
                "telemetry_unavailable",
                "sustained_heat",
                "supervisor_identity",
                "supervisor_lost",
                "supervisor_deadline",
                "signal_SIGTERM",
            }
            if (
                status.get("reason") not in recoverable
                and status["state"] != "dead_without_final_status"
            ):
                raise ValueError("This terminal reason requires a new scientific decision")
            report = load(OUT / "report.json") if (OUT / "report.json").exists() else {}
            if report.get("reason") in {"validation_not_below_unigram", "low_throughput"}:
                raise ValueError("A failed scientific gate requires a new decision")
            checkpoint.latest(run.checkpoints)
            train_cfg = OUT / "training.json"
            stages = ((True, 600), (True, 1800), (True, BUDGET))
        else:
            if args.resume_reviewed:
                raise ValueError("No run exists to resume")
            train_cfg = model_and_configs(probe=False)
            stages = ((False, 600), (True, 1800), (True, BUDGET))
        reason = "supervisor_error"
        try:
            for resume, seconds in stages:
                reason = segment(
                    run,
                    train_cfg,
                    OUT / "cache",
                    args.telemetry,
                    seconds,
                    resume=resume,
                    production=True,
                    min_speed=0.7 * test["input_tokens_s"],
                )
                if reason != "max_seconds":
                    break
        finally:
            publish(run, "finished", reason)
            Path(args.telemetry).with_name("stop").touch()
        return 0 if reason in {"max_steps", "max_input_tokens"} else 2


def cfg_vocab():
    return load(OUT / "tokenizer-selection.json")["vocab_size"]


if __name__ == "__main__":
    sys.exit(main())
