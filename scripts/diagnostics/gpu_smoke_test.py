"""Exercise tensor math, causal attention, training, and checkpoint round-trips."""

import argparse
import math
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


def tensor_checks(torch, device, dtype):
    cpu = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    torch.testing.assert_close(cpu.sum(), torch.tensor(10.0))
    transfer = cpu.to(device=device, dtype=dtype)
    check_device(transfer, device)
    torch.testing.assert_close(transfer.cpu().float(), cpu)
    created = torch.ones((2, 2), device=device, dtype=dtype)
    check_device(created, device)
    product = created @ transfer
    check_device(product, device)
    torch.testing.assert_close(product.cpu().float(), torch.tensor([[4.0, 6.0], [4.0, 6.0]]))
    torch.testing.assert_close(product.sum().cpu().float(), torch.tensor(20.0))
    signed = torch.tensor([-2.0, 2.0], device=device, dtype=dtype)
    activated = torch.nn.functional.gelu(signed)
    check_device(activated, device)
    tolerance = 0.015 if dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(
        activated.cpu().float(),
        torch.nn.functional.gelu(signed.cpu().float()),
        atol=tolerance,
        rtol=tolerance,
    )
    report("pass", "tensor_creation_transfer_matmul_reduction_activation", dtype=str(dtype))


def attention_check(torch, device, dtype):
    functional = torch.nn.functional
    query = torch.randn(1, 2, 12, 16, device=device, dtype=dtype, requires_grad=True)
    key, value = (torch.randn_like(query, requires_grad=True) for _ in range(2))
    actual = functional.scaled_dot_product_attention(query, key, value, is_causal=True)
    check_device(actual, device)
    with torch.no_grad():
        q, k, v = (x.float().cpu() for x in (query, key, value))
        mask = torch.ones(12, 12, dtype=torch.bool).tril()
        scores = (q @ k.transpose(-2, -1) / math.sqrt(16)).masked_fill(~mask, float("-inf"))
        expected = scores.softmax(-1) @ v
        tolerance = 0.03 if dtype == torch.bfloat16 else 0.005
        torch.testing.assert_close(actual.float().cpu(), expected, atol=tolerance, rtol=tolerance)
    actual.float().square().mean().backward()
    for tensor in (query, key, value):
        check_device(tensor.grad, device)
        require(torch.isfinite(tensor.grad).all().item(), "Non-finite attention gradient")
        require(torch.count_nonzero(tensor.grad).item() > 0, "Zero attention gradient")
    report("pass", "causal_attention_and_gradients", dtype=str(dtype))


def training_check(torch, device, dtype):
    functional = torch.nn.functional
    model = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.GELU(), torch.nn.Linear(16, 4)).to(
        device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, foreach=False)
    inputs = torch.eye(4, device=device).repeat(8, 1)
    labels = torch.arange(4, device=device).repeat(8)
    before = [weight.detach().clone() for weight in model.parameters()]
    mixed = dtype != torch.float32
    scaled = dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=128, enabled=scaled)
    losses = []

    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.autocast(device.type, dtype=dtype) if mixed else nullcontext()
        with autocast:
            logits = model(inputs)
        check_device(logits, device)
        require(logits.dtype == dtype, f"Expected {dtype} logits; got {logits.dtype}")
        # ROCm autocast may leave cross-entropy in reduced precision. Compute the loss in FP32.
        loss = functional.cross_entropy(logits.float(), labels)
        check_device(loss, device)
        reference = functional.cross_entropy(logits.detach().float().cpu(), labels.cpu())
        torch.testing.assert_close(loss.detach().cpu(), reference)
        value = loss.item()
        require(math.isfinite(value), "Non-finite loss")
        losses.append(value)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        for parameter in model.parameters():
            require(parameter.grad is not None, "Missing parameter gradient")
            check_device(parameter.grad, device)
            require(torch.isfinite(parameter.grad).all().item(), "Non-finite parameter gradient")
        require(
            any(torch.count_nonzero(p.grad).item() for p in model.parameters()), "Zero gradients"
        )
        scaler.step(optimizer)
        scaler.update()
        if len(losses) == 1:
            require(
                any(not torch.equal(x, y) for x, y in zip(before, model.parameters(), strict=True)),
                "AdamW did not update weights on the first step",
            )

    require(
        losses[-1] < losses[0] * 0.5, f"Insufficient loss decrease: {losses[0]} -> {losses[-1]}"
    )
    report(
        "pass",
        "forward_cross_entropy_backward_gradients_adamw",
        dtype=str(dtype),
        mixed_precision=mixed,
        steps=len(losses),
        initial_loss=losses[0],
        final_loss=losses[-1],
    )
    with TemporaryDirectory(prefix="smoke-", dir=ROOT / "artifacts") as path:
        state_path = Path(path) / "state.pt"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, state_path)
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        restored = torch.optim.AdamW(model.parameters(), foreach=False)
        restored.load_state_dict(state["optimizer"])
        torch.testing.assert_close(restored.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            expected = model(inputs)
            for parameter in model.parameters():
                parameter.zero_()
            model.load_state_dict(state["model"])
            torch.testing.assert_close(model(inputs), expected, rtol=0, atol=0)
    report("pass", "model_optimizer_checkpoint", dtype=str(dtype))


def smoke(args):
    cases = ["fp32", "fp16", "bf16"]
    try:
        torch, device, information = prepare_torch(args)
        report("pass", "pytorch_device", **information)
    except (RuntimeError, ImportError, OSError, ValueError) as error:
        report("fail", "pytorch_device", error=f"{type(error).__name__}: {error}")
        for precision in cases:
            report("not_run", precision, reason="Device initialization failed")
        raise SystemExit(1) from None
    dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    for index, precision in enumerate(cases):
        if precision != "fp32" and device.type == "cpu":
            report("not_run", precision, reason="CPU validation covers FP32 only")
            continue
        if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            report("not_run", precision, reason="Native BF16 is not advertised for the GPU")
            continue
        try:
            dtype = dtypes[precision]
            tensor_checks(torch, device, dtype)
            attention_check(torch, device, dtype)
            training_check(torch, device, dtype)
            report("pass", precision)
        except (AssertionError, RuntimeError, OSError, ValueError) as error:
            report("fail", precision, error=f"{type(error).__name__}: {error}")
            for pending in cases[index + 1 :]:
                report("not_run", pending, reason=f"Stopped after failure in {precision}")
            raise SystemExit(1) from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    device_options(parser)
    raise SystemExit(supervise(smoke, parser.parse_args()))
