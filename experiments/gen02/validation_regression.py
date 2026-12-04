"""Evaluate the frozen GEN-00 and GEN-01 checkpoints on VALIDATION only."""

import argparse
import json
import time
from pathlib import Path

from filelock import FileLock

from llm_lab.model import Decoder, DecoderConfig
from llm_lab.train import checkpoint
from llm_lab.train.batching import FragmentSet, evaluation_plan
from llm_lab.train.cache import cache_identity, verify_cache
from llm_lab.train.config import TrainConfig
from llm_lab.train.control import write_json_atomic
from llm_lab.train.engine import evaluate, select_device
from llm_lab.train.telemetry import thermal_reason


def validation(lab, out, telemetry):
    import torch

    torch.set_num_threads(2)
    runs = lab / "artifacts/train"
    gen00 = runs / "EXP-PRETRAIN-001"
    gen01 = runs / "GEN01-RECOVERY/continuation"
    authority00 = json.loads((gen00 / "validation-full.json").read_text())
    base00 = next(row for row in authority00["results"] if row["step"] == 6000)
    authority01 = json.loads((runs / "GEN01-G17/validation.json").read_text())
    references = [
        (gen00, "run/checkpoints/step-000006000", 6000, base00["loss"], base00["state_sha256"]),
        (
            gen01,
            "best/step-000069097",
            69097,
            authority01["best"]["full"]["loss"],
            authority01["best"]["identity"]["state_sha256"],
        ),
        (
            gen01,
            "run/checkpoints/step-000069643",
            69643,
            authority01["terminal"]["full"]["loss"],
            authority01["terminal"]["identity"]["state_sha256"],
        ),
    ]
    with FileLock(lab / "artifacts/diagnostic.lock", timeout=0):
        started = time.monotonic()
        elapsed_limit = 900
        ledger = out / "gpu-ledger.json"
        entries = json.loads(ledger.read_text()) if ledger.exists() else []
        if sum(item.get("used", item["reserved"]) for item in entries) + elapsed_limit > 36000:
            raise ValueError("GPU budget exhausted")
        if reason := thermal_reason(telemetry):
            raise RuntimeError(f"Validation refused: {reason}")
        entry = {"stage": "G-3", "reserved": elapsed_limit}
        entries.append(entry)
        write_json_atomic(ledger, entries)
        results = {}

        def guard():
            if time.monotonic() - started >= elapsed_limit:
                return "evaluation_budget"
            return thermal_reason(telemetry)

        try:
            device = select_device("gpu", 8)
            for directory, relative, step, expected_loss, expected_hash in references:
                if reason := guard():
                    raise RuntimeError(f"Validation stopped: {reason}")
                settings = json.loads((directory / "run/run.json").read_text())
                cfg = TrainConfig.from_dict(settings["config"])
                stored = checkpoint.verify(directory / relative)
                cache = Path(settings["cache"])
                manifest = verify_cache(cache, splits=("validation",))
                if stored["step"] != step or stored["state_sha256"] != expected_hash:
                    raise ValueError("Checkpoint identity differs")
                if cache_identity(manifest) != stored["fingerprint"]["cache"]:
                    raise ValueError("Frozen validation cache differs")
                model_cfg = DecoderConfig(**stored["fingerprint"]["model"])
                state = checkpoint.load(directory / relative, stored["fingerprint"])
                model = Decoder(model_cfg, device=device)
                model.load_state_dict(state["model"])
                del state
                fragments = FragmentSet(cache, "validation", model_cfg.max_context)
                batches = evaluation_plan(fragments, cfg.microbatch, cfg.seed, None)
                result = evaluate(
                    model,
                    fragments,
                    batches,
                    device,
                    cfg.precision,
                    cfg.batching.pad_multiple,
                    guard=guard,
                )
                delta = result["loss"] - expected_loss
                results[str(step)] = {
                    **result,
                    "expected_loss": expected_loss,
                    "delta": delta,
                    "pass": abs(delta) <= 1e-4,
                }
                write_json_atomic(out / "g3-validation.json", results)
                del model
        finally:
            entry["used"] = round(time.monotonic() - started, 3)
            write_json_atomic(ledger, entries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lab", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--telemetry", type=Path, required=True)
    args = cli.parse_args()
    validation(args.lab, args.output, args.telemetry)
