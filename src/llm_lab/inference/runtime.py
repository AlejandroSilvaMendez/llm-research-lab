"""Device setup for inference: explicit CPU, or GPU under the compute lock and telemetry."""

from contextlib import contextmanager

import torch
from filelock import FileLock, Timeout

from llm_lab.train.config import ROOT
from llm_lab.train.control import Thermal
from llm_lab.train.engine import select_device

from .generate import Generator
from .loader import load_model

CPU_THREADS = 8
MAX_GPU_C = 80
SUSTAINED_C = 75
SUSTAINED_S = 30.0
STALE_S = 30
VRAM_LIMIT_GIB = 4


class GpuGuard:
    """Stop at 80 C, on missing telemetry, or after 30 s at or above 75 C."""

    def __init__(self, thermal, clock):
        self.thermal = thermal
        self.clock = clock
        self.hot_since = None
        self.maximum = None

    def __call__(self):
        reason, temperature = self.thermal.check()
        if reason:
            return reason
        self.maximum = temperature if self.maximum is None else max(self.maximum, temperature)
        if temperature < SUSTAINED_C:
            self.hot_since = None
            return None
        self.hot_since = self.clock() if self.hot_since is None else self.hot_since
        return "sustained_heat" if self.clock() - self.hot_since >= SUSTAINED_S else None


@contextmanager
def session(device="cpu", *, telemetry=None, pin=None):
    """Yield a ready Generator. A GPU request never falls back to CPU."""
    import time

    if device == "cpu":
        torch.set_num_threads(CPU_THREADS)
        target = select_device("cpu", VRAM_LIMIT_GIB)
        yield Generator(load_model(pin), device=target, precision="fp32")
        return
    if not telemetry:
        raise ValueError("GPU inference requires --telemetry from the Windows sampler")
    (ROOT / "artifacts").mkdir(exist_ok=True)
    lock = FileLock(ROOT / "artifacts" / "diagnostic.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        raise ValueError("Another GPU workload holds the compute lock") from None
    try:
        target = select_device("gpu", VRAM_LIMIT_GIB)
        guard = GpuGuard(Thermal(telemetry, MAX_GPU_C, True, STALE_S), time.monotonic)
        blocked = guard()
        if blocked:
            raise RuntimeError(f"GPU inference refused: {blocked}")
        loaded = load_model(pin, device=target)
        yield Generator(loaded, device=target, precision="bf16", guard=guard)
    finally:
        lock.release()
