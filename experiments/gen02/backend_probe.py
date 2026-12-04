"""Issue #14 G-1: bounded ROCm backend compatibility on synthetic tensors only."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock

from llm_lab.train.control import write_json_atomic
from llm_lab.train.telemetry import thermal_reason


def child():
    if reason := thermal_reason(os.environ["LLM_LAB_GPU_PROBE_TELEMETRY"]):
        raise RuntimeError(f"GPU probe refused: {reason}")
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    from llm_lab.train.engine import select_device

    torch.set_num_threads(2)
    device = select_device("gpu", 2)
    info = torch.cuda.get_device_properties(device)
    if "gfx1200" not in info.gcnArchName:
        raise RuntimeError("Unexpected GPU architecture")
    print(json.dumps({"architecture": info.gcnArchName, "hip": torch.version.hip}), flush=True)
    for backend in (SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION):
        for length in (128, 256, 512, 1024):
            try:
                tensors = [
                    torch.randn(
                        1, 12, length, 64, device=device, dtype=torch.bfloat16
                    ).requires_grad_()
                    for _ in range(3)
                ]
                with sdpa_kernel(backend):
                    result = scaled_dot_product_attention(*tensors, is_causal=True)
                    result.float().square().mean().backward()
                ok = bool(torch.isfinite(result).all()) and all(
                    bool(torch.isfinite(tensor.grad).all()) for tensor in tensors
                )
                print(json.dumps({"backend": str(backend), "length": length, "ok": ok}), flush=True)
                if not ok:
                    raise FloatingPointError("Nonfinite forward or backward")
            except RuntimeError as error:
                print(
                    json.dumps(
                        {
                            "backend": str(backend),
                            "length": length,
                            "unsupported": str(error).splitlines()[0],
                        }
                    ),
                    flush=True,
                )
    for variant in ("foreach", "fused"):
        try:
            parameter = torch.nn.Parameter(torch.randn(256, 256, device=device))
            optimizer = torch.optim.AdamW([parameter], **{variant: True})
            parameter.square().mean().backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            ok = bool(torch.isfinite(parameter).all())
            print(json.dumps({"adamw": variant, "ok": ok}), flush=True)
            if not ok:
                raise FloatingPointError("Nonfinite AdamW")
        except RuntimeError as error:
            print(
                json.dumps({"adamw": variant, "unsupported": str(error).splitlines()[0]}),
                flush=True,
            )
    try:
        op = torch.compile(lambda tensor: tensor.square().mean(), dynamic=False, fullgraph=True)
        sample = torch.ones(512, device=device, dtype=torch.bfloat16, requires_grad=True)
        loss = op(sample)
        loss.backward()
        torch.cuda.synchronize(device)
        print(json.dumps({"compile": bool(torch.isfinite(sample.grad).all())}), flush=True)
    except RuntimeError as error:
        print(json.dumps({"compile": False, "error": str(error).splitlines()[0]}), flush=True)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = args.output / "gpu-ledger.json"
    total_budget = 10 * 3600
    reservation = 180
    with FileLock(args.compute_lock, timeout=0):
        entries = json.loads(ledger.read_text()) if ledger.exists() else []
        if sum(row.get("used", row["reserved"]) for row in entries) + reservation > total_budget:
            raise ValueError("Issue #14 GPU budget is exhausted")
        if reason := thermal_reason(args.telemetry):
            raise ValueError(f"GPU probe refused: {reason}")
        entry = {"stage": "G-1", "reserved": reservation}
        entries.append(entry)
        write_json_atomic(ledger, entries)
        start = time.monotonic()
        results = []
        try:
            for option in ("off", "on"):
                if reason := thermal_reason(args.telemetry):
                    raise RuntimeError(f"GPU probe stopped: {reason}")
                env = dict(os.environ, LLM_LAB_GPU_PROBE_TELEMETRY=str(args.telemetry))
                env.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)
                if option == "on":
                    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
                with (args.output / f"aotriton-{option}.log").open("w") as log:
                    process = subprocess.Popen(
                        [sys.executable, __file__, "--child"],
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                    )
                    case_deadline = min(start + reservation, time.monotonic() + 85)
                    try:
                        while process.poll() is None:
                            if reason := thermal_reason(args.telemetry):
                                raise RuntimeError(f"GPU probe stopped: {reason}")
                            if time.monotonic() >= case_deadline:
                                results.append({"option": option, "timed_out": True})
                                break
                            time.sleep(0.5)
                        else:
                            results.append({"option": option, "exit_code": process.returncode})
                            if process.returncode:
                                break
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(2)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
        finally:
            entry["used"] = round(time.monotonic() - start, 3)
            write_json_atomic(ledger, entries)
            write_json_atomic(args.output / "g1-summary.json", {"cases": results, **entry})


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        child()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--telemetry", type=Path, required=True)
        parser.add_argument("--compute-lock", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        run(parser.parse_args())
