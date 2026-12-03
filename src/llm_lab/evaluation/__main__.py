"""FASE 07 evaluation, driven by configs/eval/phase07-protocol.json.

validation  rehearse the evaluator on validation, per language, with count baselines
battery     generate the frozen prompts and fact probes
test        tokenize and score the reserved split once; requires --open-test FASE-07
memorization  exact matches between the battery outputs and train
latency     generation timings and memory on CPU
"""

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from llm_lab.inference.generate import Sampling
from llm_lab.inference.loader import weights_digest
from llm_lab.inference.runtime import CPU_THREADS, session
from llm_lab.train.cache import sha256_file, verify_cache
from llm_lab.train.config import ROOT
from llm_lab.train.control import write_json_atomic

from . import battery, overlap, reserved, scoring

PROTOCOL = ROOT / "configs/eval/phase07-protocol.json"
OUTPUT = ROOT / "artifacts/eval/phase07"
TEST_CACHE = ROOT / "datasets/eval-cache/DATASET-0001-test-bpe8192"


def git(*command):
    return subprocess.check_output(["git", *command], cwd=ROOT, text=True).strip()


def frozen_commit():
    """The commit that holds the protocol and the code. The tree must be clean."""
    if git("status", "--porcelain"):
        raise RuntimeError("The checkout has uncommitted changes; the protocol is not frozen")
    return git("rev-parse", "HEAD")


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if sha256_file(ROOT / protocol["prompts"]) != protocol["prompts_sha256"]:
        raise ValueError("The prompt file differs from the frozen protocol")
    return protocol


def header(protocol, generator, commit):
    return {
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "protocol_sha256": sha256_file(PROTOCOL),
        "backend": f"{generator.device.type} {generator.precision}",
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
    }


def checked_cache(protocol):
    cache = ROOT / protocol["token_cache"]
    manifest = verify_cache(cache)
    for key, expected in protocol["token_cache_sha256"].items():
        split, part = key.split("_")
        if manifest["splits"][split][f"{part}_sha256"] != expected:
            raise ValueError("Token cache differs from the frozen protocol")
    return cache, manifest


def score_split(protocol, generator, docs):
    """Model and baselines on one split, with the model's weights checked before and after."""
    settings = protocol["scoring"]
    fragments = reserved.DocumentFragments(docs, generator.config.max_context)
    before = weights_digest(generator.model)
    started = time.perf_counter()
    nll, targets = scoring.model_scores(
        generator,
        fragments,
        batch_size=settings["batch_size"],
        pad_multiple=settings["pad_multiple"],
    )
    seconds = time.perf_counter() - started
    if weights_digest(generator.model) != before:
        raise RuntimeError("Weights changed during evaluation")
    if any(p.grad is not None or p.requires_grad for p in generator.model.parameters()):
        raise RuntimeError("Gradients are present during evaluation")
    cache, _ = checked_cache(protocol)
    ids, offsets = reserved.cached_split(cache, "train")
    train = reserved.DocumentFragments(
        reserved.Documents(
            ids, offsets, np.zeros(len(offsets) - 1, np.uint8), np.zeros(len(offsets) - 1)
        ),
        generator.config.max_context,
    )
    baselines = scoring.CountBaselines(train, generator.config.vocab_size)
    options = {"resamples": settings["bootstrap_resamples"], "seed": settings["bootstrap_seed"]}
    result = {"model": scoring.summarize(docs, fragments, nll, targets, **options)}
    for name, values in baselines.scores(fragments).items():
        result[name] = scoring.summarize(docs, fragments, values, targets, **options)
    result.update(
        fragments=len(fragments),
        model_seconds=round(seconds, 1),
        targets_per_second=round(int(targets.sum()) / seconds),
        weights_sha256=before,
        weights_unchanged=True,
    )
    result["overlap_with_train"] = overlap.split_overlap(
        ids, offsets, docs, protocol["overlap_window_tokens"]
    )
    return result


def command_validation(protocol, generator):
    corpus = reserved.approved_corpus(protocol)
    cache, manifest = checked_cache(protocol)
    docs = reserved.annotate_validation(corpus, cache, manifest)
    return score_split(protocol, generator, docs)


def command_test(protocol, generator, authorization):
    if authorization != reserved.AUTHORIZATION:
        raise PermissionError(f"Pass --open-test {reserved.AUTHORIZATION}")
    if not TEST_CACHE.exists():
        reserved.build_test_cache(TEST_CACHE, protocol, authorization=authorization)
    docs, manifest = reserved.load_test_cache(TEST_CACHE, protocol)
    return {"cache": manifest, **score_split(protocol, generator, docs)}


def command_battery(protocol, generator):
    prompts = json.loads((ROOT / protocol["prompts"]).read_text(encoding="utf-8"))
    before = weights_digest(generator.model)
    records = battery.run_battery(generator, prompts["battery"], protocol["decodings"])
    facts = battery.run_facts(generator, prompts["facts"])
    if weights_digest(generator.model) != before:
        raise RuntimeError("Weights changed during generation")
    return {"samples": records, "facts": facts, "weights_unchanged": True}


def command_memorization(protocol, generator):
    results = json.loads((OUTPUT / "battery.json").read_text(encoding="utf-8"))
    cache, _ = checked_cache(protocol)
    ids, offsets = reserved.cached_split(cache, "train")
    sequences = [
        [t for t in s["ids"] if t != generator.config.eos_id] for s in results["samples"]
    ]
    matches = overlap.generation_matches(
        ids, offsets, sequences, report_width=protocol["overlap_window_tokens"]
    )
    return {
        "window_tokens": protocol["overlap_window_tokens"],
        "samples": [
            {"id": s["id"], "decoding": s["decoding"], **m}
            for s, m in zip(results["samples"], matches, strict=True)
        ],
    }


def command_latency(protocol, generator):
    """Prefill and per-token decode time for three prompt lengths, on synthetic token IDs."""
    rows = []
    word = " the"
    for length in (32, 128, 400):
        text = word * (length - 1)
        runs = [
            generator.complete(text, Sampling(max_new_tokens=32, seed=1, temperature=1.0))
            for _ in range(3)
        ]
        best = sorted(runs, key=lambda r: r["decode_seconds"])[1]
        rows.append(
            {
                "prompt_tokens": best["prompt_tokens"],
                "new_tokens": best["new_tokens"],
                "prefill_ms": round(1000 * best["prefill_seconds"], 1),
                "decode_ms_per_token": round(
                    1000 * best["decode_seconds"] / max(best["decode_tokens"], 1), 1
                ),
                "decode_tokens_per_s": round(
                    best["decode_tokens"] / max(best["decode_seconds"], 1e-9), 1
                ),
            }
        )
    return {
        "runs_per_length": 3,
        "reported": "median by decode time",
        "rows": rows,
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="llm_lab.evaluation", description=__doc__)
    parser.add_argument(
        "command", choices=("validation", "battery", "test", "memorization", "latency")
    )
    parser.add_argument("--open-test")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--telemetry")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rehearsal", action="store_true", help="allow an uncommitted tree")
    args = parser.parse_args(argv)
    output = args.output or OUTPUT / f"{args.command}.json"
    if args.command == "test" and (args.rehearsal or args.device != "cpu"):
        parser.error("test runs only on the frozen commit, on CPU")
    if args.command == "test" and output.exists():
        parser.error("test was already evaluated; a technical re-run must be documented")
    protocol = load_protocol()
    commit = None if args.rehearsal else frozen_commit()
    output.parent.mkdir(parents=True, exist_ok=True)
    with session(args.device, telemetry=args.telemetry) as generator:
        if torch.get_num_threads() != CPU_THREADS and args.device == "cpu":
            raise RuntimeError("Unexpected CPU thread count")
        if args.command == "test":
            result = command_test(protocol, generator, args.open_test)
        else:
            result = globals()[f"command_{args.command}"](protocol, generator)
        payload = {**header(protocol, generator, commit), **result}
    write_json_atomic(output, payload)
    if args.command in ("validation", "test"):
        shown = {k: v for k, v in payload.items() if k != "cache"}
        print(json.dumps(shown, indent=1))
    else:
        print(json.dumps({"written": str(output.relative_to(ROOT))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
