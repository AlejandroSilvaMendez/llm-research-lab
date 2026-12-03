"""Measure real-cache reading, padding and forward cost without any weight update."""

import time

import torch
from filelock import FileLock

from llm_lab.model import Decoder, DecoderConfig

from .batching import FragmentSet, epoch_plan, evaluation_plan, padding_statistics, plan_digest
from .cache import verify_cache
from .config import ROOT, TrainConfig
from .control import Thermal, utc_now, write_json_atomic
from .engine import autocast, evaluate, select_device


def read_epoch(fragments, plan, pad_multiple):
    """Collate a whole epoch from the memory map and count targets exactly."""
    started = time.perf_counter()
    targets = 0
    for indices in plan:
        batch = fragments.collate(indices, pad_multiple)
        targets += int((batch[:, 1:] != 0).sum())
    return targets, time.perf_counter() - started


def forward_cost(model, fragments, plan, device, precision, pad_multiple, count, thermal):
    selected = plan[:count]
    for indices in selected[:3]:
        ids = torch.from_numpy(fragments.collate(indices, pad_multiple)).to(device)
        with torch.inference_mode(), autocast(device, precision):
            model(ids, compute_loss=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    read = inputs = targets = positions = 0
    started = time.perf_counter()
    for indices in selected:
        before = time.perf_counter()
        array = fragments.collate(indices, pad_multiple)
        read += time.perf_counter() - before
        ids = torch.from_numpy(array).to(device)
        with torch.inference_mode(), autocast(device, precision):
            model(ids, compute_loss=True).loss.item()
        inputs += int(fragments.lengths[indices].sum())
        targets += fragments.targets(indices)
        positions += array.size
        reason = thermal.check()[0]
        if reason:
            raise RuntimeError(f"Dry run stopped: {reason}")
    elapsed = time.perf_counter() - started
    result = {
        "batches": len(selected),
        "seconds": elapsed,
        "read_seconds": read,
        "read_fraction": read / elapsed,
        "input_tokens": inputs,
        "targets": targets,
        "padding_fraction": 1 - inputs / positions,
        "input_tokens_per_s": inputs / elapsed,
        "targets_per_s": targets / elapsed,
    }
    if device.type == "cuda":
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    return result


def dry_run(args):
    config = TrainConfig.load(args.config)
    model_config = DecoderConfig.from_json(ROOT / config.model_config)
    started = time.perf_counter()
    manifest = verify_cache(args.cache)
    verification_seconds = time.perf_counter() - started
    pad = config.batching.pad_multiple
    train = FragmentSet(args.cache, "train", model_config.max_context)
    validation = FragmentSet(args.cache, "validation", model_config.max_context)
    summary = {
        "schema_version": 1,
        "started_utc": utc_now(),
        "weight_updates": 0,
        "cache_kind": manifest["kind"],
        "cache_verification_seconds": verification_seconds,
        "splits": {
            name: {
                "documents": item.documents,
                "fragments": len(item),
                "transitions": item.transitions,
                "full_length_fragments": int((item.lengths == item.context).sum()),
            }
            for name, item in (("train", train), ("validation", validation))
        },
        "epoch": [],
        "forward": [],
    }
    plans = {}
    for microbatch in args.microbatches:
        for pool in sorted({0, config.batching.pool_batches}):
            begin = time.perf_counter()
            plan = epoch_plan(train.lengths, microbatch, config.seed, 0, pool)
            build = time.perf_counter() - begin
            targets, seconds = read_epoch(train, plan, pad)
            if targets != train.transitions:
                raise RuntimeError("Epoch targets differ from the cached transitions")
            summary["epoch"].append(
                {
                    "microbatch": microbatch,
                    "pool_batches": pool,
                    "plan_seconds": build,
                    "read_collate_seconds": seconds,
                    "plan_sha256": plan_digest(plan),
                    **padding_statistics(train, plan, pad),
                }
            )
            plans[(microbatch, pool)] = plan
    device = select_device(args.device, config.safety.vram_limit_gib)
    thermal = Thermal(
        args.telemetry,
        config.safety.max_gpu_c,
        config.safety.require_telemetry and device.type == "cuda",
        config.safety.telemetry_stale_s,
    )
    with FileLock(ROOT / "artifacts" / "diagnostic.lock", timeout=0):
        model = Decoder(model_config, device=device).eval()
        snapshot = [p.detach().clone() for p in model.parameters()]
        gpu_started = time.perf_counter()
        for microbatch in args.microbatches:
            plan = plans[(microbatch, config.batching.pool_batches)]
            result = forward_cost(
                model, train, plan, device, config.precision, pad, args.forward_batches, thermal
            )
            summary["forward"].append({"microbatch": microbatch, **result})
        plan = evaluation_plan(validation, config.microbatch, config.seed, args.validation_batches)
        summary["validation_untrained"] = evaluate(
            model, validation, plan, device, config.precision, pad
        )
        summary["validation_untrained"]["complete_split"] = (
            summary["validation_untrained"]["targets"] == validation.transitions
        )
        summary["gpu_seconds"] = time.perf_counter() - gpu_started
        unchanged = all(
            torch.equal(x, y) for x, y in zip(snapshot, model.parameters(), strict=True)
        )
        if not unchanged:
            raise RuntimeError("Weights changed during a dry run")
        summary["weights_unchanged"] = unchanged
    summary["finished_utc"] = utc_now()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output.resolve(), summary)
    return summary
