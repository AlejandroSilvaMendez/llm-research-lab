"""Shared process limits and explicit PyTorch device selection."""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[2]
GIB = 1024**3


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def device_options(parser: argparse.ArgumentParser):
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--gpu-name", default="Radeon RX 9060 XT")
    parser.add_argument("--timeout", type=int, choices=range(5, 46), metavar="5..45", default=45)


def report(status, check, **details):
    print(json.dumps({"status": status, "check": check, **details}), flush=True)


def select_device(torch, args):
    if args.device == "cpu":
        return torch.device("cpu")

    require(torch.version.hip is not None, "PyTorch has no HIP runtime (torch.version.hip=None)")
    require(torch.cuda.is_available(), "HIP build found, but no GPU is available to PyTorch")
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    matches = [i for i, name in enumerate(devices) if args.gpu_name.casefold() in name.casefold()]
    require(len(matches) == 1, f"Expected one GPU matching {args.gpu_name!r}; found {devices}")
    return torch.device("cuda", matches[0])


def describe_device(torch, device):
    information = {
        "device": str(device),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
    }
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        information.update(
            gpu=torch.cuda.get_device_name(device),
            gpu_free_bytes=free_bytes,
            gpu_total_bytes=total_bytes,
            gpu_arch=getattr(torch.cuda.get_device_properties(device), "gcnArchName", None),
        )
    return information


def prepare_torch(args):
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    device = select_device(torch, args)
    information = describe_device(torch, device)
    if device.type == "cuda":
        require(information["gpu_free_bytes"] >= 6 * GIB, "Less than 6 GiB of free VRAM")
        torch.cuda.set_device(device)
        physical_bytes = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4 * GIB / physical_bytes), device)
        torch.cuda.manual_seed_all(20261202)
    return torch, device, information


def check_device(tensor, device):
    require(tensor.device == device, f"Tensor is on {tensor.device}; expected {device}")


def supervise(target, args):
    if psutil.virtual_memory().available < 8 * GIB:
        report("fail", "resource_preflight", error="Less than 8 GiB of available system RAM")
        return 1
    directory = ROOT / "artifacts"
    directory.mkdir(exist_ok=True)
    try:
        with FileLock(directory / "diagnostic.lock", timeout=0):
            return run_child(target, args)
    except Timeout:
        report("not_run", "resource_lock", error="Another diagnostic is running in this checkout")
        return 2


def run_child(target, args):
    child = multiprocessing.get_context("spawn").Process(target=target, args=(args,))
    child.start()
    observed = psutil.Process(child.pid)
    peak_rss = 0
    deadline = time.monotonic() + args.timeout
    try:
        while child.is_alive():
            try:
                peak_rss = max(peak_rss, observed.memory_info().rss)
            except psutil.NoSuchProcess:
                break
            if peak_rss > 4 * GIB or time.monotonic() >= deadline:
                report("fail", "resource_limit", rss_bytes=peak_rss, timeout_s=args.timeout)
                return 1
            child.join(0.1)
        child.join()
        report("pass", "process_supervision", sampled_peak_rss_bytes=peak_rss)
        return child.exitcode if child.exitcode in (0, 1, 2) else 1
    except KeyboardInterrupt:
        report("not_run", "interrupted")
        return 130
    finally:
        if child.is_alive():
            child.terminate()
            child.join(2)
        if child.is_alive():
            child.kill()
            child.join()
        child.close()
