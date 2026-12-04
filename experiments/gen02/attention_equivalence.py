"""Issue #14 G-2 synthetic attention comparison using the GEN-02 reference model."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from filelock import FileLock
from torch.nn.attention import SDPBackend

from llm_lab.model import Decoder, DecoderConfig
from llm_lab.train.control import write_json_atomic
from llm_lab.train.engine import autocast, select_device
from llm_lab.train.telemetry import thermal_reason


def repeat(cfg, device, ids, precision, causal, backend, guard):
    before = torch.cuda.memory_allocated(device)
    model = Decoder(cfg, device=device, causal_padding=causal, attention_backend=backend)
    model.train()
    times = []
    peak = 0
    for index in range(6):
        if reason := guard():
            raise RuntimeError(reason)
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        with autocast(device, precision):
            output = model(ids, compute_loss=True)
        output.loss.backward()
        torch.cuda.synchronize(device)
        if index >= 2:
            times.append(time.monotonic() - start)
        peak = max(peak, torch.cuda.max_memory_allocated(device) - before)
    return model, float(output.loss.detach()), statistics.median(times), peak


def compare_gradients(a, b):
    dot, norm1, norm2 = 0.0, 0.0, 0.0
    for x, y in zip(a.parameters(), b.parameters(), strict=True):
        x, y = x.grad.flatten().float(), y.grad.flatten().float()
        dot += float(torch.dot(x, y))
        norm1 += float(torch.dot(x, x))
        norm2 += float(torch.dot(y, y))
    return dot / (norm1 * norm2) ** 0.5


def main(lab, out, telemetry):
    ledger = out / "gpu-ledger.json"
    config_path = lab / "artifacts/train/GEN02-PREP/model-gen02.json"
    cfg = DecoderConfig.from_json(config_path)
    if cfg.dropout:
        raise ValueError("This fixed comparison expects zero dropout")
    duration = 300
    torch.set_num_threads(2)
    with FileLock(lab / "artifacts/diagnostic.lock", timeout=0):
        entries = json.loads(ledger.read_text()) if ledger.exists() else []
        if sum(item.get("used", item["reserved"]) for item in entries) + duration > 36000:
            raise ValueError("GPU budget exhausted")
        if reason := thermal_reason(telemetry):
            raise RuntimeError(reason)
        entry = {"stage": "G-2 attention", "reserved": duration}
        entries.append(entry)
        write_json_atomic(ledger, entries)
        started = time.monotonic()
        summary = {}

        def guard():
            if time.monotonic() - started >= duration:
                return "experiment_budget"
            return thermal_reason(telemetry)

        try:
            device = select_device("gpu", 7)
            random = torch.Generator(device="cpu").manual_seed(14)
            ids = torch.randint(4, cfg.vocab_size, (4, 512), generator=random).to(device)
            ids[-1, 432:] = cfg.pad_id
            ids[-2, 481:] = cfg.pad_id
            args = (cfg, device, ids, "bf16")
            baseline, loss0, time0, peak0 = repeat(*args, False, SDPBackend.MATH, guard)
            summary["explicit_mask_math"] = dict(loss=loss0, seconds=time0, peak_bytes=peak0)
            for name, backend in (
                ("causal_math", SDPBackend.MATH),
                ("causal_flash", SDPBackend.FLASH_ATTENTION),
                ("causal_efficient", SDPBackend.EFFICIENT_ATTENTION),
            ):
                model, loss, seconds, peak = repeat(*args, True, backend, guard)
                cos = compare_gradients(baseline, model)
                summary[name] = {
                    "loss": loss,
                    "loss_delta": loss - loss0,
                    "gradient_cosine": cos,
                    "seconds": seconds,
                    "speedup": time0 / seconds,
                    "peak_bytes": peak,
                    "passes_equivalence": abs(loss - loss0) <= 1e-3 and cos >= 0.999,
                }
                del model
                write_json_atomic(out / "g2-attention.json", summary)
        finally:
            entry["used"] = round(time.monotonic() - started, 3)
            write_json_atomic(ledger, entries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lab", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--telemetry", type=Path, required=True)
    args = cli.parse_args()
    main(args.lab, args.output, args.telemetry)
