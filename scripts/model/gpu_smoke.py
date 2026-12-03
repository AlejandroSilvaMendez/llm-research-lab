"""Verify the GEN-00 decoder on the AMD GPU with a fixed synthetic batch. Not pretraining."""

import argparse
import json
import math
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from llm_lab.diagnostics import (  # noqa: E402
    ROOT,
    check_device,
    device_options,
    prepare_torch,
    report,
    require,
    supervise,
)

SEED = 20261202
BATCH, LENGTH = 4, 128


def git_state():
    def run(*command):
        return subprocess.check_output(["git", "-C", str(ROOT), *command], text=True).strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def synthetic_batch(torch, config, device):
    generator = torch.Generator().manual_seed(SEED)
    ids = torch.randint(4, config.vocab_size, (BATCH, LENGTH), generator=generator)
    ids[:, 0] = config.bos_id
    ids[:, -1] = config.eos_id
    for row, length in ((1, 96), (3, 64)):
        ids[row, length - 1] = config.eos_id
        ids[row, length:] = config.pad_id
    return ids.to(device)


def autocast(torch, device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device.type, dtype=torch.bfloat16)


def correctness(torch, Decoder, config, device, precision):
    ids = synthetic_batch(torch, config, device)
    model = Decoder(config, device=device).eval()
    reference = Decoder(config).eval()
    with torch.inference_mode():
        expected = reference(ids.cpu(), compute_loss=True)
        with autocast(torch, device, precision):
            actual = model(ids, compute_loss=True)
            changed = ids.clone()
            changed[0, 64:-1] = changed[0, 64:-1].flip(0)
            altered = model(changed)
            alone = model(ids[3:4, :64])
    check_device(actual.logits, device)
    expected_dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    require(actual.logits.dtype == expected_dtype, f"Unexpected logits {actual.logits.dtype}")
    require(actual.loss.dtype == torch.float32, "Loss must be FP32")
    require(torch.isfinite(actual.logits).all().item(), "Non-finite logits")
    require(torch.count_nonzero(actual.logits[3, 64:]).item() == 0, "Padding logits not masked")
    tolerance = 1e-3 if precision == "fp32" else 0.08
    parity = (actual.logits.float().cpu() - expected.logits).abs().max().item()
    causal = (altered.logits[0, :64].float() - actual.logits[0, :64].float()).abs().max().item()
    padding = (alone.logits[0].float() - actual.logits[3, :64].float()).abs().max().item()
    future = (altered.logits[0, 64:].float() - actual.logits[0, 64:].float()).abs().max().item()
    require(parity <= tolerance, f"CPU/GPU parity {parity}")
    require(causal <= tolerance, f"Future tokens changed past logits by {causal}")
    require(padding <= tolerance, f"Padded and unpadded rows differ by {padding}")
    require(future > tolerance, "Perturbation had no effect")
    loss_gap = abs(actual.loss.item() - expected.loss.item())
    require(loss_gap <= (1e-4 if precision == "fp32" else 0.02), f"Loss gap {loss_gap}")
    return {
        "tolerance": tolerance,
        "max_logit_diff_vs_cpu_fp32": parity,
        "max_past_diff_after_future_change": causal,
        "max_padded_vs_unpadded_diff": padding,
        "loss_gap_vs_cpu_fp32": loss_gap,
        "target_count": actual.target_count.item(),
    }


def training(torch, Decoder, config, device, precision, steps):
    ids = synthetic_batch(torch, config, device)
    model = Decoder(config, device=device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, foreach=False)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    losses, norms = [], []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with autocast(torch, device, precision):
            output = model(ids, compute_loss=True)
        require(output.loss.dtype == torch.float32, "Loss must be FP32")
        output.loss.backward()
        for parameter in model.parameters():
            require(parameter.grad is not None, "Missing gradient")
            require(torch.isfinite(parameter.grad).all().item(), "Non-finite gradient")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(output.loss.item())
        norms.append(norm.item())
        require(math.isfinite(losses[-1]), "Non-finite loss")
    require(
        all(not torch.equal(x, y) for x, y in zip(before, model.parameters(), strict=True)),
        "A parameter tensor was never updated",
    )
    require(losses[-1] < losses[0], f"Loss did not decrease: {losses[0]} -> {losses[-1]}")
    require(model.output_weight is model.embedding.weight, "Weight tying lost")
    result = {
        "steps": steps,
        "batch": BATCH,
        "length": LENGTH,
        "learning_rate": 1e-3,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "first_grad_norm": norms[0],
        "last_grad_norm": norms[-1],
    }
    if device.type == "cuda":
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)

    model.eval()
    with TemporaryDirectory(prefix="decoder-smoke-", dir=ROOT / "artifacts") as directory:
        path = Path(directory) / "state.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        restored = Decoder(config, device=device).eval()
        restored.load_state_dict(state["model"])
        torch.optim.AdamW(restored.parameters(), foreach=False).load_state_dict(state["optimizer"])
        with torch.inference_mode():
            torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)
    result["state_dict_round_trip"] = "exact"
    return result


def smoke(args):
    torch, device, information = prepare_torch(args)
    from llm_lab.model import Decoder, DecoderConfig

    config = DecoderConfig.from_json(ROOT / "configs" / "model" / "gen00.json")
    parameters = sum(p.numel() for p in Decoder(config).parameters())
    require(parameters == config.parameter_count, "Parameter count mismatch")
    summary = {
        "schema_version": 1,
        "data": "synthetic random IDs, fixed batch",
        "seed": SEED,
        "git": git_state(),
        "backend": information,
        "unique_parameters": parameters,
        "attention_kernel": "SDPA MATH",
        "cases": {},
    }
    report("pass", "pytorch_device", unique_parameters=parameters, **information)
    precisions = ("fp32", "bf16") if device.type == "cuda" else ("fp32",)
    for precision in precisions:
        case = {"correctness": correctness(torch, Decoder, config, device, precision)}
        report("pass", "decoder_correctness", precision=precision, **case["correctness"])
        case["training"] = training(torch, Decoder, config, device, precision, args.steps)
        printable = {k: v for k, v in case["training"].items() if k != "losses"}
        report("pass", "decoder_adamw", precision=precision, **printable)
        summary["cases"][precision] = case
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    device_options(parser)
    parser.add_argument("--steps", type=int, choices=range(20, 51), metavar="20..50", default=30)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(supervise(smoke, parser.parse_args()))
