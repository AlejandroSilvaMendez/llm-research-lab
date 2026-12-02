"""Measure bounded matrix math and causal-attention training steps."""

import argparse
import csv
import itertools
import json
import math
import os
import statistics
import sys
import time
import tomllib
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from llm_lab.diagnostics import (  # noqa: E402
    GIB,
    ROOT,
    check_device,
    device_options,
    prepare_torch,
    report,
    require,
    supervise,
)

TIMINGS = ("matmul_ms", "forward_ms", "backward_ms", "optimizer_ms")


def read_config(path):
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    bounds = {"seed": (0, 2**32 - 1), "repeats": (2, 10), "matrix_size": (64, 1024)}
    for key, (lower, upper) in bounds.items():
        value = config.get(key)
        require(type(value) is int and lower <= value <= upper, f"Invalid {key}: {value}")
    for key, maximum in (("batches", 8), ("sequence_lengths", 256)):
        values = config.get(key)
        require(isinstance(values, list) and 1 <= len(values) <= 3, f"Invalid {key}: {values}")
        require(
            all(type(value) is int and 1 <= value <= maximum for value in values)
            and len(set(values)) == len(values),
            f"Invalid {key}: {values}",
        )
    return config


def timed(operation, synchronize):
    synchronize()
    start = time.perf_counter_ns()
    result = operation()
    synchronize()
    return result, (time.perf_counter_ns() - start) / 1e6


def benchmark_case(torch, device, dtype, batch, length, config):
    gpu = device.type == "cuda"
    mixed = dtype != torch.float32
    size = config["matrix_size"]
    process = psutil.Process()
    peak_rss = process.memory_info().rss

    def synchronize():
        if gpu:
            torch.cuda.synchronize(device)

    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    matrix = torch.randn(size, size, device=device, dtype=dtype)
    layer = torch.nn.Linear(64, 3 * 64).to(device)
    values = torch.randn(batch, length, 64, device=device)
    optimizer = torch.optim.AdamW(layer.parameters(), foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=dtype == torch.float16)

    def forward():
        with torch.autocast(device.type, dtype=dtype) if mixed else nullcontext():
            q, k, v = layer(values).reshape(batch, length, 4, 3, 16).permute(3, 0, 2, 1, 4)
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            check_device(output, device)
            require(output.dtype == dtype, f"Unexpected attention dtype: {output.dtype}")
            return output.float().square().mean()

    def step():
        scaler.step(optimizer)
        scaler.update()

    measurements = {key: [] for key in TIMINGS}
    before = layer.weight.detach().clone()
    for index in range(config["repeats"] + 1):
        product, matmul_ms = timed(lambda: matrix @ matrix, synchronize)
        check_device(product, device)
        optimizer.zero_grad(set_to_none=True)
        loss, forward_ms = timed(forward, synchronize)
        _, backward_ms = timed(lambda loss=loss: scaler.scale(loss).backward(), synchronize)
        _, optimizer_ms = timed(step, synchronize)
        require(math.isfinite(loss.item()), "Non-finite benchmark loss")
        if index == 0:
            require(torch.isfinite(product).all().item(), "Non-finite matmul result")
            check_device(layer.weight.grad, device)
            require(torch.isfinite(layer.weight.grad).all().item(), "Non-finite benchmark gradient")
            require(not torch.equal(layer.weight, before), "Benchmark optimizer did not update")
        else:
            times = (matmul_ms, forward_ms, backward_ms, optimizer_ms)
            for label, value in zip(TIMINGS, times, strict=True):
                measurements[label].append(value)
        peak_rss = max(peak_rss, process.memory_info().rss)

    reserved = torch.cuda.max_memory_reserved(device) if gpu else None
    require(reserved is None or reserved <= 4 * GIB, "Exceeded 4 GiB reserved VRAM")
    medians = {key: round(statistics.median(values), 6) for key, values in measurements.items()}
    matmul_seconds = statistics.median(measurements["matmul_ms"]) / 1000
    return {
        "status": "pass",
        "precision": str(dtype).removeprefix("torch."),
        "batch": batch,
        "sequence": length,
        "matrix_size": size,
        "repeats": config["repeats"],
        **medians,
        "matmul_gflops": round(2 * size**3 / matmul_seconds / 1e9, 3),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
        "gpu_peak_reserved_bytes": reserved,
        "sampled_rss_bytes": peak_rss,
    }


def save_results(directory, evidence):
    directory.mkdir(parents=True, exist_ok=False)
    rows = evidence["rows"]
    (directory / "benchmark.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / "benchmark.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    metrics = (
        *TIMINGS,
        "matmul_gflops",
        "sampled_rss_bytes",
        "gpu_peak_allocated_bytes",
        "gpu_peak_reserved_bytes",
    )
    lines = [
        "# Benchmark sintético",
        "",
        f"Dispositivo `{evidence['runtime'].get('device', evidence['requested_device'])}`.",
        "Mediana de repeticiones después de un calentamiento por caso.",
        "Tiempos en ms, RSS y VRAM en bytes. VRAM sin valor cuando no aplica.",
        "Los resultados solo representan la carga sintética medida.",
        "",
        "| Precisión | Batch | Secuencia | Estado | " + " | ".join(metrics) + " |",
        "| --- | ---: | ---: | --- |" + " ---: |" * len(metrics),
    ]
    for row in rows:
        values = [row.get(key) for key in ("precision", "batch", "sequence", "status", *metrics)]
        lines.append(
            "| " + " | ".join("—" if value is None else str(value) for value in values) + " |"
        )
    errors = [str(row["reason"]) for row in rows if "reason" in row]
    lines.extend(["", *(f"- {error}" for error in dict.fromkeys(errors))])
    (directory / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(args):
    config = args.configuration
    evidence = {"requested_device": args.device, "config": config, "runtime": {}, "rows": []}
    try:
        torch, device, evidence["runtime"] = prepare_torch(args)
        torch.manual_seed(config["seed"])
        dtypes = [torch.float32]
        if device.type == "cuda":
            dtypes.append(torch.float16)
            if torch.cuda.is_bf16_supported(including_emulation=False):
                dtypes.append(torch.bfloat16)
            else:
                evidence["rows"].append(
                    {
                        "status": "not_run",
                        "precision": "bfloat16",
                        "reason": "Native BF16 unavailable",
                    }
                )
        else:
            for precision in ("float16", "bfloat16"):
                evidence["rows"].append(
                    {
                        "status": "not_run",
                        "precision": precision,
                        "reason": "CPU baseline is FP32 only",
                    }
                )
        combinations = list(
            itertools.product(dtypes, sorted(config["batches"]), sorted(config["sequence_lengths"]))
        )
        for index, (dtype, batch, length) in enumerate(combinations):
            settings = {
                "precision": str(dtype).removeprefix("torch."),
                "batch": batch,
                "sequence": length,
            }
            try:
                row = benchmark_case(torch, device, dtype, batch, length, config)
            except (RuntimeError, AssertionError, OSError, ValueError) as error:
                row = {"status": "fail", **settings, "reason": f"{type(error).__name__}: {error}"}
                evidence["rows"].append(row)
                for pending_dtype, pending_batch, pending_length in combinations[index + 1 :]:
                    evidence["rows"].append(
                        {
                            "status": "not_run",
                            "precision": str(pending_dtype).removeprefix("torch."),
                            "batch": pending_batch,
                            "sequence": pending_length,
                            "reason": "Stopped after an earlier benchmark case failed",
                        }
                    )
                report("fail", "benchmark_case", **settings, error=row["reason"])
                break
            evidence["rows"].append(row)
            report("pass", "benchmark_case", **settings)
    except (ImportError, RuntimeError, OSError, ValueError) as error:
        evidence["rows"].append({"status": "fail", "reason": f"{type(error).__name__}: {error}"})
        report("fail", "benchmark_init", error=str(error))
    save_results(args.output, evidence)
    print(args.output, flush=True)
    if any(row["status"] == "fail" for row in evidence["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    device_options(parser)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/diagnostics/benchmark.toml")
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / f"benchmark-{run_id}")
    args = parser.parse_args()
    try:
        args.configuration = read_config(args.config)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not os.access(ROOT, os.W_OK):
        parser.error(f"Repository is not writable: {ROOT}")
    raise SystemExit(supervise(run_benchmark, args))
