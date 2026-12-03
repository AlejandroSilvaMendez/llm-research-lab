"""Compare a continuous run with one interrupted at a step boundary and resumed by a new process.

Synthetic fixture data only. Every segment is a separate CLI process.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from llm_lab.train import checkpoint  # noqa: E402
from llm_lab.train.cache import build_fixture  # noqa: E402


def cli(*arguments):
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "llm_lab.train", *map(str, arguments)],
        cwd=ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=480,
    )
    if result.returncode:
        raise RuntimeError(f"{arguments[0]} failed: {result.stderr[-2000:]}")
    return time.monotonic() - started


def events(run, kind):
    lines = (run / "events.jsonl").read_text().splitlines()
    return [entry for entry in map(json.loads, lines) if entry["event"] == kind]


def final(run):
    path, manifest, rejected = checkpoint.latest(run / "checkpoints")
    if rejected:
        raise RuntimeError("Unexpected rejected checkpoint")
    return torch.load(path / "state.pt", map_location="cpu", weights_only=True), manifest


def tensor_difference(a, b):
    """Largest absolute difference over two nested structures; non-tensors must be equal."""
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise RuntimeError("State keys differ")
        return max((tensor_difference(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise RuntimeError("State lengths differ")
        return max((tensor_difference(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if torch.is_tensor(a):
        if torch.equal(a, b):
            return 0.0
        return (a.double() - b.double()).abs().max().item()
    if a != b:
        raise RuntimeError(f"State values differ: {a!r} != {b!r}")
    return 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("gpu", "cpu"), required=True)
    parser.add_argument("--precision", choices=("fp32", "bf16"), required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--split", type=int, default=20)
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--telemetry")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.split < args.steps <= 200:
        raise SystemExit("Expected 0 < split < steps <= 200")
    work = args.output.resolve()
    work.mkdir(parents=True)
    cache = work / "fixture-cache"
    # The small CPU fixture makes the comparison cross an epoch boundary.
    manifest = build_fixture(cache, train=8 if args.device == "cpu" else 400, validation=40)
    config = json.loads((ROOT / "configs/train/smoke.json").read_text())
    config.update(precision=args.precision, microbatch=args.microbatch)
    if args.device == "cpu":
        config["limits"]["max_seconds"] = 450
    config["intervals"].update(
        log_every=1, eval_every=max(1, args.split), checkpoint_every=args.steps
    )
    if args.device == "cpu":
        config["intervals"]["eval_batches"] = 2
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config, indent=2))
    common = ["--telemetry", args.telemetry] if args.telemetry else []

    def start(name, steps):
        cli(
            "start", "--run-dir", work / name, "--config", config_path, "--cache", cache,
            "--device", args.device, "--max-steps", steps, *common,
        )  # fmt: skip

    seconds = {}
    clock = time.monotonic()
    start("continuous", args.steps)
    seconds["continuous"] = time.monotonic() - clock
    clock = time.monotonic()
    start("interrupted", args.split)
    cli("resume", "--run-dir", work / "interrupted", "--max-steps", args.steps, *common)
    seconds["interrupted_and_resumed"] = time.monotonic() - clock

    expected, _ = final(work / "continuous")
    actual, checkpoint_manifest = final(work / "interrupted")
    differences = {
        part: tensor_difference(expected[part], actual[part])
        for part in ("model", "optimizer", "schedule", "sampler", "rng")
    }
    counters = {k: v for k, v in expected["counters"].items() if k != "train_seconds"}
    if counters != {k: v for k, v in actual["counters"].items() if k != "train_seconds"}:
        raise RuntimeError("Counters differ")
    steps = {name: events(work / name, "step") for name in ("continuous", "interrupted")}
    keys = ("step", "lr", "targets", "input_tokens", "cursor", "epoch")
    if [[s[k] for k in keys] for s in steps["continuous"]] != [
        [s[k] for k in keys] for s in steps["interrupted"]
    ]:
        raise RuntimeError("Batch sequence or schedule differs")
    losses = {name: [s["loss"] for s in values] for name, values in steps.items()}
    loss_gap = max(abs(a - b) for a, b in zip(*losses.values(), strict=True))
    exact = loss_gap == 0 and not any(differences.values())
    if args.device == "cpu" and not exact:
        raise RuntimeError(f"CPU resumption is not exact: {differences}, loss gap {loss_gap}")
    if loss_gap > 1e-2 or differences["model"] > 1e-2:
        raise RuntimeError(f"Resumed run diverged: {differences}, loss gap {loss_gap}")
    if losses["continuous"][-1] >= losses["continuous"][0]:
        raise RuntimeError("Fixture loss did not decrease")
    timed = steps["continuous"][min(5, len(steps["continuous"]) - 1) :]
    summary = {
        "device": args.device,
        "precision": args.precision,
        "data": "synthetic fixture documents",
        "fixture": manifest["splits"],
        "steps": args.steps,
        "interrupted_after": args.split,
        "microbatch": args.microbatch,
        "accumulation": config["accumulation"],
        "bitwise_equal": exact,
        "max_state_difference": differences,
        "max_loss_difference": loss_gap,
        "counters": counters,
        "epochs_crossed": actual["sampler"]["epoch"],
        "first_loss": losses["continuous"][0],
        "last_loss": losses["continuous"][-1],
        "evaluation_losses": [e["loss"] for e in events(work / "continuous", "evaluation")],
        "median_step_seconds": sorted(s["seconds"] for s in timed)[len(timed) // 2],
        "input_tokens_per_s": sum(s["input_tokens"] for s in timed)
        / sum(s["seconds"] for s in timed),
        "read_fraction": sum(s["read_seconds"] for s in timed) / sum(s["seconds"] for s in timed),
        "padding_fraction": sum(s["padding_fraction"] for s in timed) / len(timed),
        "peak_reserved_bytes": steps["continuous"][-1].get("peak_reserved_bytes"),
        "max_gpu_c": max((s["gpu_c"] for s in steps["continuous"] if "gpu_c" in s), default=None),
        "checkpoint_bytes": checkpoint_manifest["state_bytes"],
        "checkpoint_seconds": [e["seconds"] for e in events(work / "continuous", "checkpoint")],
        "process_wall_seconds": seconds,
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
