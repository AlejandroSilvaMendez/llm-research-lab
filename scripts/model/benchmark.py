"""Bounded forward and full training-step benchmark of the GEN-00 decoder on synthetic IDs."""

import argparse
import itertools
import json
import statistics
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpu_smoke import git_state  # noqa: E402

from llm_lab.diagnostics import (  # noqa: E402
    GIB,
    ROOT,
    device_options,
    prepare_torch,
    report,
    require,
    supervise,
)

# The diagnostics helper caps the process at this much VRAM.
VRAM_CAP_BYTES = 4 * GIB
HARD_LOAD_LIMIT_S = 600


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    require(0 < config["load_budget_s"] <= config["process_timeout_s"], "Invalid time budget")
    require(config["process_timeout_s"] <= HARD_LOAD_LIMIT_S, "GPU session is limited to 10 min")
    require(1 <= config["warmup"] <= 10 and 3 <= config["repeats"] <= 30, "Invalid repetitions")
    require(max(config["contexts"]) <= 1024 and max(config["batches"]) <= 8, "Case too large")
    require(set(config["precisions"]) <= {"fp32", "bf16"}, "Unsupported precision")
    require(set(config["modes"]) <= {"forward", "train_step"}, "Unsupported mode")
    return config


def run_case(torch, Decoder, model_config, device, mode, precision, batch, context, config):
    gpu = device.type == "cuda"

    def synchronize():
        if gpu:
            torch.cuda.synchronize(device)

    if gpu:
        torch.cuda.empty_cache()
    model = Decoder(replace(model_config, max_context=context), device=device)
    training = mode == "train_step"
    model.train(training)
    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False) if training else None
    )
    generator = torch.Generator().manual_seed(config["seed"])
    ids = torch.randint(4, model_config.vocab_size, (batch, context), generator=generator)
    ids = ids.to(device)

    def step():
        context_manager = (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if precision == "bf16"
            else nullcontext()
        )
        if not training:
            with torch.inference_mode(), context_manager:
                return model(ids).logits[0, -1, 0]
        optimizer.zero_grad(set_to_none=True)
        with context_manager:
            loss = model(ids, compute_loss=True).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss.detach()

    def timed():
        synchronize()
        start = time.perf_counter()
        value = step()
        synchronize()
        elapsed = time.perf_counter() - start
        require(torch.isfinite(value).item(), "Non-finite benchmark output")
        return elapsed * 1000

    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    first_ms = timed()
    for _ in range(config["warmup"] - 1):
        timed()
    samples = [timed() for _ in range(config["repeats"])]
    median = statistics.median(samples)
    result = {
        "mode": mode,
        "precision": precision,
        "batch": batch,
        "context": context,
        "status": "measured",
        "first_call_ms": first_ms,
        "samples_ms": samples,
        "median_ms": median,
        "min_ms": min(samples),
        "max_ms": max(samples),
        "input_tokens_per_s": batch * context / (median / 1000),
    }
    if gpu:
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    return result


def benchmark(args):
    config = read_config(args.config)
    torch, device, information = prepare_torch(args)
    from llm_lab.model import Decoder, DecoderConfig

    model_config = DecoderConfig.from_json(ROOT / "configs" / "model" / "gen00.json")
    results = []
    summary = {
        "schema_version": 1,
        "started_utc": datetime.now(UTC).isoformat(),
        "data": "synthetic random IDs without padding",
        "git": git_state(),
        "backend": information,
        "attention_kernel": "SDPA MATH",
        "optimizer": "AdamW foreach=False, gradient clipping 1.0",
        "unique_parameters": model_config.parameter_count,
        "vram_cap_bytes": VRAM_CAP_BYTES if device.type == "cuda" else None,
        "config": config,
        "results": results,
    }
    report("pass", "pytorch_device", **information)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    peaks = {}
    cases = itertools.product(
        config["modes"], config["precisions"], config["contexts"], config["batches"]
    )
    for mode, precision, context, batch in cases:
        case = {"mode": mode, "precision": precision, "batch": batch, "context": context}
        previous = peaks.get((mode, precision, context))
        # Peak memory grows at most linearly with batch size, so this bound is conservative.
        predicted = previous[1] * batch / previous[0] if previous else 0
        if time.monotonic() - start >= config["load_budget_s"]:
            result = {**case, "status": "not_run", "reason": "load budget reached"}
        elif predicted > config["memory_guard_fraction"] * VRAM_CAP_BYTES:
            result = {
                **case,
                "status": "not_run",
                "reason": "predicted memory above guard",
                "predicted_bytes": int(predicted),
            }
        else:
            result = run_case(
                torch, Decoder, model_config, device, mode, precision, batch, context, config
            )
            if "peak_reserved_bytes" in result:
                peaks[(mode, precision, context)] = (batch, result["peak_reserved_bytes"])
        results.append(result)
        summary["elapsed_s"] = time.monotonic() - start
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        report(
            "pass" if result["status"] == "measured" else "not_run",
            "benchmark_case",
            **{key: value for key, value in result.items() if key not in ("status", "samples_ms")},
        )
    summary["finished_utc"] = datetime.now(UTC).isoformat()
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report("pass", "benchmark_complete", elapsed_s=summary["elapsed_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    device_options(parser)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/model/benchmark.json")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.timeout = read_config(arguments.config)["process_timeout_s"]
    raise SystemExit(supervise(benchmark, arguments))
